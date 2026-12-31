use super::BATCH_ROOTS;
use super::model::Size;
use crate::expansion::{
    GROUP, REDUCE, SPLITS, TILED_SHARED, UNITS, ff_factors, ff_gradients, ff_inputs, ff_merge,
    ff_product, ff_scan, ff_scan_parts, ff_settle, ff_settle_parts, ff_tiled, ff_tiled_cast,
    ff_tiled_gelu, ff_tiled_reverse, ff_tiled_skip, ff_totals, ff_weights,
};
use crate::rows::{
    GAIN_LANES, ff_add, ff_cast, ff_cast_scanned, ff_gain_total, ff_gelu_backward_scanned,
    ff_gelu_scanned, ff_norm, ff_norm_backward, ff_norm_backward_narrow, ff_norm_gain,
    ff_norm_gain_narrow, ff_norm_packed, ff_skip,
};
use crate::wide::{
    ff_wide_cast, ff_wide_gelu, ff_wide_reverse, ff_wide_skip, ff_wide_staged, ff_wide_sum,
};
use cubecl::bytes::Bytes;
use cubecl::features::{MmaConfig, ScaledMmaConfig};
use cubecl::future::block_on;
use cubecl::prelude::*;
use cubecl::server::{Handle, Overlap};
use cubecl::std::tensor::TensorHandle;
use cubecl::{e2m1x2, e4m3};
use std::io::{self, ErrorKind};

// One caller and stream. Never rebind a write for another write until sync_writes:
// a successful overwrite can clear the claim on a failed launch.
pub(crate) struct Dispatch {
    pub(crate) client: Client,
    pub(crate) size: Size,
    // Whether the card multiplies NVFP4 codes. Without it every board
    // projection takes the BF16 products.
    native: bool,
    pub(super) first_root: u32,
    // Logging only: while Some, middle attention launches also keep each
    // cube's largest |Q·K|/8 here, in launch order.
    pub(super) peaks: Option<Vec<TensorHandle>>,
    writes: Vec<Handle>,
    statuses: Vec<(TensorHandle, Option<u32>)>,
    slab: Option<(TensorHandle, usize)>,
    totals: Vec<(Handle, Option<u32>)>,
    pub(crate) underflows: u64,
    pub(crate) clips: u64,
}

// Statuses below SHARED slots take aligned views of one zeroed slab. At the
// next sync each slot becomes a 0/1 flag, so the single fold of the slab,
// gaps included, stays far below 2^30. Larger statuses fold one level into
// the slab first.
const SLAB: usize = 1 << 18;
const SHARED: usize = 1 << 16;

// Keep sixteen allocation sizes per doubling for reuse across uneven passes.
fn padded(n: usize) -> usize {
    let mut step = 1usize;
    while n > step.strict_mul(32) {
        step = step.strict_mul(2);
    }
    return n.div_ceil(step).strict_mul(step);
}

pub(crate) fn threads(units: usize) -> u32 {
    return u32::try_from(units).expect("Pilot cube widths fit in u32");
}

pub(crate) fn arg(tensor: &TensorHandle) -> BufferArg {
    return tensor.clone().binding().into_buffer_arg();
}

// All tensors here are flat, contiguous and allocated by this dispatch.
pub(crate) fn input<T: CubeElement>(tensor: &TensorHandle, n: usize) -> io::Result<BufferArg> {
    if tensor.dtype != T::cube_type() || tensor.shape()[0] != n {
        return Err(ErrorKind::InvalidInput.into());
    }
    return Ok(arg(tensor));
}

// Even at the largest cube width ABSOLUTE_POS fits in u32.
pub(crate) fn grid(cubes: usize) -> io::Result<CubeCount> {
    let x = u32::try_from(cubes)
        .ok()
        .filter(|&x| x > 0 && x <= u32::MAX / threads(REDUCE))
        .ok_or(ErrorKind::InvalidInput)?;
    return Ok(CubeCount::Static(x, 1, 1));
}

impl Dispatch {
    pub(crate) fn new(client: &Client, size: Size) -> io::Result<Self> {
        let reduce = threads(REDUCE);
        let properties = client.properties();
        let hw = &properties.hardware;
        let bf = ElemType::Float(cubecl::ir::FloatKind::BF16);
        let wide = MmaConfig {
            a_type: bf,
            b_type: bf,
            cd_type: f32::cube_type(),
            m: 16,
            n: 8,
            k: 16,
        };
        let native = ScaledMmaConfig {
            a_type: e2m1x2::cube_type(),
            b_type: e2m1x2::cube_type(),
            cd_type: f32::cube_type(),
            scales_type: e4m3::cube_type(),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 4,
        };
        if !client.features().matmul.mma.contains(&wide)
            || (hw.plane_size_min, hw.plane_size_max) != (32, 32)
            || hw.max_shared_memory_size < REDUCE * (size_of::<f32>() + size_of::<u32>())
            || hw.max_bindings < 10
            || hw.max_units_per_cube < reduce
            || hw.max_cube_dim.0 < reduce
            || hw.max_cube_count.0 < u32::MAX / reduce
            || properties.memory.alignment < 4
            || !properties.memory.alignment.is_multiple_of(4)
        {
            return Err(ErrorKind::Unsupported.into());
        }
        return Ok(Self {
            client: client.clone(),
            size,
            native: client.features().matmul.scaled_mma.contains(&native),
            first_root: 0,
            peaks: None,
            writes: Vec::new(),
            statuses: Vec::new(),
            slab: None,
            totals: Vec::new(),
            underflows: 0,
            clips: 0,
        });
    }

    fn bytes<T: CubeElement>(&self, n: usize) -> io::Result<usize> {
        // The board FF at the hard root limit covers even a full model slab.
        let (d, ..) = self.size.shape();
        let elements = d.strict_mul(2 * 64 * BATCH_ROOTS);
        if !(1..=elements).contains(&n) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let bytes = n.strict_mul(size_of::<T>());
        if u64::try_from(bytes).expect("Pilot tensors fit in u64")
            > self.client.properties().memory.max_page_size
        {
            return Err(ErrorKind::OutOfMemory.into());
        }
        return Ok(bytes);
    }

    fn bind<T: CubeElement>(
        &mut self,
        handle: Handle,
        n: usize,
        bytes: usize,
    ) -> io::Result<TensorHandle> {
        if handle.service != self.client.service_id()
            || handle.size_in_used() != u64::try_from(bytes).expect("Pilot tensors fit in u64")
            || handle.offset_start.unwrap_or(0) != 0
            || self
                .writes
                .iter()
                .any(|h| handle.overlap(h) != Overlap::Disjoint)
        {
            return Err(ErrorKind::InvalidData.into());
        }
        let tensor = TensorHandle::new_contiguous([n], handle, T::cube_type());
        self.write(&tensor);
        return Ok(tensor);
    }

    pub(crate) fn write(&mut self, tensor: &TensorHandle) {
        self.writes.push(tensor.handle.clone());
    }

    // Both offsets add to the original handle. Its end can already trim
    // allocator padding. Trim further to scope lengths and failure claims.
    pub(crate) fn view<T: CubeElement>(
        &self,
        parent: &TensorHandle,
        start: usize,
        n: usize,
    ) -> io::Result<TensorHandle> {
        let len = parent.shape()[0];
        if parent.dtype != T::cube_type()
            || parent.handle.offset_start.unwrap_or(0) != 0
            || start >= len
            || n == 0
            || n > len.strict_sub(start)
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        let bytes = |count: usize| {
            u64::try_from(count.strict_mul(size_of::<T>())).expect("Pilot tensors fit in u64")
        };
        let offset = bytes(start);
        if !offset.is_multiple_of(self.client.properties().memory.alignment) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let tail = len.strict_sub(start).strict_sub(n);
        let handle = parent
            .handle
            .clone()
            .offset_start(offset)
            .offset_end(bytes(tail));
        if handle.size_in_used() != bytes(n) {
            return Err(ErrorKind::InvalidData.into());
        }
        return Ok(TensorHandle::new_contiguous([n], handle, T::cube_type()));
    }

    pub(crate) fn empty<T: CubeElement>(&mut self, n: usize) -> io::Result<TensorHandle> {
        let capacity = match self.size {
            Size::Pilot => n,
            Size::Xl => padded(n),
        };
        let bytes = self.bytes::<T>(capacity)?;
        let used = n.strict_mul(size_of::<T>());
        let trim = u64::try_from(bytes.strict_sub(used)).expect("tensor bytes fit in u64");
        return self.bind::<T>(self.client.empty(bytes).offset_end(trim), n, used);
    }

    pub(crate) fn upload<T: CubeElement>(&mut self, values: Vec<T>) -> io::Result<TensorHandle> {
        let n = values.len();
        let bytes = self.bytes::<T>(n)?;
        return self.bind::<T>(self.client.create(Bytes::from_elems(values)), n, bytes);
    }

    pub(crate) fn bad(&mut self, n: usize) -> io::Result<TensorHandle> {
        if n >= SHARED {
            let bad = self.empty::<u32>(n)?;
            self.statuses.push((bad.clone(), None));
            return Ok(bad);
        }
        let (slab, start) = match self.slab.take() {
            Some((slab, used)) if used.strict_add(n) <= SLAB => (slab, used),
            open => {
                self.seal(open)?;
                let slab = self.empty::<u32>(SLAB)?;
                clear::launch(
                    &self.client,
                    grid(SLAB / UNITS)?,
                    CubeDim::new_1d(threads(UNITS)),
                    arg(&slab),
                );
                (slab, 0)
            }
        };
        let bad = self.view::<u32>(&slab, start, n)?;
        let step = usize::try_from(self.client.properties().memory.alignment)
            .expect("alignment fits in usize")
            / size_of::<u32>();
        self.slab = Some((slab, start.strict_add(n).next_multiple_of(step)));
        return Ok(bad);
    }

    fn seal(&mut self, slab: Option<(TensorHandle, usize)>) -> io::Result<()> {
        if let Some((slab, used)) = slab {
            let values = self.view::<u32>(&slab, 0, used)?;
            flag::launch(
                &self.client,
                grid(used.div_ceil(UNITS))?,
                CubeDim::new_1d(threads(UNITS)),
                arg(&values),
            );
            self.statuses.push((values, None));
        }
        return Ok(());
    }

    fn counts(&mut self, n: usize, span: usize) -> io::Result<TensorHandle> {
        let counts = self.empty::<u32>((n / span).strict_mul(2))?;
        let limit = u32::try_from(n).expect("a packed field count fits in u32");
        self.statuses.push((counts.clone(), Some(limit)));
        return Ok(counts);
    }

    // Check every write before releasing scratch. Keep the folded evidence
    // on the device until the whole evaluation or update is ready.
    pub(crate) fn sync_writes(&mut self) -> io::Result<()> {
        // Large flag statuses fold once into the open slab, so one fold
        // finishes all of them.
        for (values, limit) in std::mem::take(&mut self.statuses) {
            if limit.is_some() {
                self.statuses.push((values, limit));
                continue;
            }
            let n = values.shape()[0].div_ceil(16 * REDUCE);
            let next = self.bad(n)?;
            ff_totals::launch(
                &self.client,
                grid(n)?,
                CubeDim::new_1d(threads(REDUCE)),
                arg(&values),
                arg(&next),
                1,
            );
        }
        let open = self.slab.take();
        self.seal(open)?;
        while let Some((mut values, limit)) = self.statuses.pop() {
            let fields = if limit.is_some() { 2 } else { 1 };
            while values.shape()[0] > fields {
                let chunks = (values.shape()[0] / fields).div_ceil(16 * REDUCE);
                let n = chunks.strict_mul(fields);
                let next = self.empty::<u32>(n)?;
                ff_totals::launch(
                    &self.client,
                    grid(n)?,
                    CubeDim::new_1d(threads(REDUCE)),
                    arg(&values),
                    arg(&next),
                    fields,
                );
                values = next;
            }
            self.totals.push((values.handle, limit));
        }
        if !self.writes.is_empty() {
            block_on(self.client.sync_buffers(&self.writes)).map_err(io::Error::other)?;
            self.writes.clear();
        }
        return Ok(());
    }

    // Read all folded evidence together with the FP32 results for this phase.
    // Even a veto must consume the entire batch and check every record's shape.
    pub(super) fn read_phase(&mut self, values: &[TensorHandle]) -> io::Result<Option<Vec<f32>>> {
        let result = self.read_checked(values);
        self.totals.clear();
        return result;
    }

    fn read_checked(&mut self, values: &[TensorHandle]) -> io::Result<Option<Vec<f32>>> {
        self.sync_writes()?;
        if self.totals.is_empty() {
            return Err(ErrorKind::InvalidData.into());
        }
        let handles = self
            .totals
            .iter()
            .map(|(h, _)| h.clone())
            .chain(values.iter().map(|v| v.handle.clone()))
            .collect();
        let results = self.client.read(handles).map_err(io::Error::other)?;
        if results.len() != self.totals.len().strict_add(values.len()) {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        let mut underflows = self.underflows;
        let mut clips = self.clips;
        let mut veto = false;
        for (bytes, (_, limit)) in results.iter().zip(&self.totals) {
            let (bad, low, high) = read_status(bytes, *limit)?;
            veto |= bad;
            underflows = underflows.strict_add(low);
            clips = clips.strict_add(high);
        }
        let mut output = Vec::new();
        for (bytes, v) in results[self.totals.len()..].iter().zip(values) {
            if bytes.len() != v.shape()[0].strict_mul(size_of::<f32>())
                || v.dtype != f32::cube_type()
            {
                return Err(ErrorKind::InvalidData.into());
            }
            output.extend_from_slice(f32::from_bytes(bytes));
        }
        if veto || output.iter().any(|x| !x.is_finite()) {
            return Ok(None);
        }
        self.underflows = underflows;
        self.clips = clips;
        return Ok(Some(output));
    }

    // For scoring or after mutation even a numeric failure is fatal.
    pub(crate) fn read_totals(&mut self) -> io::Result<()> {
        self.read_phase(&[])?.ok_or(ErrorKind::InvalidData)?;
        return Ok(());
    }
}

// A pack reports underflows then clips, each bounded by its scalar count.
// Every other producer folds one field with at most 2^30 events (ff_totals).
fn read_status(bytes: &[u8], limit: Option<u32>) -> io::Result<(bool, u64, u64)> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(size_of::<u32>()) {
        return Err(ErrorKind::InvalidData.into());
    }
    return match (limit, u32::from_bytes(bytes)) {
        (None, &[bad]) if bad <= 1 << 30 => Ok((bad != 0, 0, 0)),
        (Some(n), &[low, high]) if low.max(high) <= n => {
            Ok((false, u64::from(low), u64::from(high)))
        }
        _ => Err(ErrorKind::InvalidData.into()),
    };
}

pub(crate) struct Pack {
    codes: TensorHandle,
    scales: TensorHandle,
}

// Per-board outer scales and failures, as `ff_scan` writes them.
pub(crate) type Scan = (TensorHandle, TensorHandle);

// What X's producer already did for its pack: scanned X, or natively
// packed it whole with the outer scales.
pub(crate) enum Prior {
    Scanned(Scan),
    Packed(TensorHandle, Pack),
}

// The weight, G and dW of one product, with G's scans if any, and what
// becomes of its dX.
pub(crate) type Backward<'a> = (
    &'a Projection,
    &'a TensorHandle,
    &'a TensorHandle,
    Option<&'a [Scan; 2]>,
    Then<'a>,
);

// What becomes of a product's FP32 values. Tiled products run it in their
// epilogue, the others as the separate kernel on the FP32 product.
#[derive(Clone, Copy)]
pub(crate) enum Then<'a> {
    Keep,
    // The BF16 copy.
    Cast(&'a TensorHandle),
    // BF16 X plus the product, in BF16.
    Skip(&'a TensorHandle, &'a TensorHandle),
    // The BF16 activation and the plain scan of its pack. Z stays in FP32.
    Gelu(&'a TensorHandle, &'a Scan),
    // From dA and the saved Z: the rebuilt activation and dZ, with the
    // rotated scan of the activation and both scans of dZ.
    Reverse(
        &'a TensorHandle,
        &'a TensorHandle,
        &'a TensorHandle,
        &'a [Scan; 3],
    ),
}

impl Then<'_> {
    // Whether the FP32 product is a result.
    fn keeps(self) -> bool {
        return matches!(self, Then::Keep | Then::Gelu(..));
    }
}

// What a staged wide product stores: its FP32 values, their BF16 copy,
// BF16 X plus them, FP32 Z with its BF16 activation, or from dA and the
// saved Z the rebuilt activation and dZ.
#[derive(Clone, Copy)]
pub(crate) enum Wide<'a> {
    Keep(&'a TensorHandle),
    Cast(&'a TensorHandle),
    Skip(&'a TensorHandle, &'a TensorHandle),
    Gelu(&'a TensorHandle, &'a TensorHandle),
    Reverse(&'a TensorHandle, &'a TensorHandle, &'a TensorHandle),
}

impl<'a> Wide<'a> {
    // The epilogue for what becomes of a product kept in `out`.
    fn after(then: Then<'a>, out: &'a TensorHandle) -> io::Result<Self> {
        return match then {
            Then::Keep => Ok(Wide::Keep(out)),
            Then::Cast(bf16) => Ok(Wide::Cast(bf16)),
            Then::Skip(x, bf16) => Ok(Wide::Skip(x, bf16)),
            Then::Gelu(..) | Then::Reverse(..) => Err(ErrorKind::InvalidInput.into()),
        };
    }
}

// Keep both orientations of each eligible matrix until the next update.
pub(crate) struct Projection {
    i: usize,
    pub(super) o: usize,
    pub(super) weight: TensorHandle,
    native: Option<(u32, TensorHandle, [Pack; 2])>,
}

impl Projection {
    // Both orientations' packed codes, if packed natively.
    pub(super) fn codes(&self) -> Vec<TensorHandle> {
        let packs = self.native.iter().flat_map(|(_, _, packs)| packs);
        return packs.map(|pack| pack.codes.clone()).collect();
    }

    pub(super) fn check(&self, x: &TensorHandle, rows: usize) -> io::Result<()> {
        if rows == 0
            || rows > 64 * BATCH_ROOTS
            || (self.native.is_some() && !rows.is_multiple_of(64))
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        input::<u16>(x, rows.strict_mul(self.i))?;
        return Ok(());
    }
}

// One independent occurrence per real decision within the update: low word
// is the packed root index, high word the one-based attempt number.
fn draws(
    size: Size,
    step: u32,
    matrix: u32,
    visit: usize,
    first: u32,
    boards: usize,
) -> io::Result<Vec<u32>> {
    let (_, _, stages, pairs, main) = size.shape();
    let ordinal = usize::try_from(matrix / 6).expect("block index fits in usize");
    let finish = stages.strict_add(pairs.strict_mul(2));
    let end = finish.strict_add(stages).strict_sub(1);
    let tied = (stages..finish).contains(&ordinal);
    // A finish block's code is its exit's distance from the deepest (AD).
    let codes = if ordinal >= finish { 3 } else { 0 };
    if step == 0
        || ordinal >= end
        || (tied && !(1..=main).contains(&visit))
        || (!tied && visit > codes)
    {
        return Err(ErrorKind::InvalidInput.into());
    }
    // Only two visit bits precede the width bit in the Philox tag.
    // Keep Pilot's one-based visits; XL uses all four codes.
    let visit = visit.strict_sub(usize::from(tied && size == Size::Xl));
    let visit = u32::try_from(visit).expect("encoded visit fits in two bits");
    let mut words = vec![super::SEED, 2, step, matrix, visit];
    let count = u32::try_from(boards).expect("Pilot root count fits in u32");
    words.extend((first..first.strict_add(count)).flat_map(|root| [root, step]));
    return Ok(words);
}

#[cube(launch, no_contraction)]
fn clear(values: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < values.len() {
        values[i] = 0u32;
    }
}

#[cube(launch, no_contraction)]
fn flag(values: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < values.len() {
        values[i] = select(values[i] == 0, 0u32, 1u32);
    }
}

#[cube(launch, no_contraction)]
fn zero(values: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < values.len() {
        values[i] = 0.0;
    }
}

impl Dispatch {
    pub(crate) fn zeros(&mut self, n: usize) -> io::Result<TensorHandle> {
        let out = self.empty::<f32>(n)?;
        zero::launch(
            &self.client,
            grid(n.div_ceil(UNITS))?,
            CubeDim::new_1d(threads(UNITS)),
            arg(&out),
        );
        return Ok(out);
    }

    fn scan(&mut self, values: &TensorHandle, boards: usize, rotated: bool) -> io::Result<Scan> {
        let (outer, bad) = self.board_scan(boards)?;
        ff_scan::launch(
            &self.client,
            grid(boards)?,
            CubeDim::new_1d(threads(REDUCE)),
            arg(values),
            arg(&outer),
            arg(&bad),
            rotated,
        );
        return Ok((outer, bad));
    }

    // Partial peaks of whole groups, then one cube settles the matrix.
    fn scan_matrix(&mut self, weight: &TensorHandle) -> io::Result<Scan> {
        let parts = weight.shape()[0] / (16 * REDUCE);
        let peaks = self.empty::<f32>(parts)?;
        let failures = self.empty::<u32>(parts)?;
        let units = CubeDim::new_1d(threads(REDUCE));
        ff_scan_parts::launch(
            &self.client,
            grid(parts)?,
            units,
            arg(weight),
            arg(&peaks),
            arg(&failures),
        );
        let (outer, bad) = self.board_scan(1)?;
        ff_settle_parts::launch(
            &self.client,
            grid(1)?,
            units,
            arg(&peaks),
            arg(&failures),
            arg(&outer),
            arg(&bad),
        );
        return Ok((outer, bad));
    }

    // Producers that scan what they store fill these instead of `ff_scan`.
    pub(crate) fn board_scan(&mut self, boards: usize) -> io::Result<Scan> {
        return Ok((self.empty::<f32>(boards)?, self.bad(boards)?));
    }

    fn pack(&mut self, n: usize) -> io::Result<Pack> {
        // Each product binds the same n/16 bytes as n/64 four-byte vectors.
        return Ok(Pack {
            codes: self.empty::<u32>(n / 8)?,
            scales: self.empty::<u8>(n / 16)?,
        });
    }

    pub(crate) fn projection(
        &mut self,
        weight: TensorHandle,
        i: usize,
        o: usize,
        native: Option<u32>,
    ) -> io::Result<Projection> {
        let (d, h, ..) = self.size.shape();
        let ff = d.strict_mul(2);
        let time_ff = h.strict_mul(2);
        let board = [(d, d), (d, ff), (ff, d)].contains(&(i, o));
        if !board
            && (native.is_some()
                || ![
                    (64, d),
                    (h, h),
                    (h, d),
                    (d, h),
                    (h, time_ff),
                    (time_ff, h),
                    (d, crate::policy::WIDTH),
                ]
                .contains(&(i, o)))
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        let n = i.strict_mul(o);
        let source = input::<u16>(&weight, n)?;
        let packed = if let Some(matrix) = native.filter(|_| self.native) {
            let (outer, bad) = self.scan_matrix(&weight)?;
            let forward = self.pack(n)?;
            let transpose = self.pack(n)?;
            let counts = self.counts(n, 256)?;
            ff_weights::launch(
                &self.client,
                grid(n / 256)?,
                CubeDim::new_1d(32),
                source,
                arg(&outer),
                arg(&bad),
                arg(&forward.codes),
                arg(&forward.scales),
                arg(&transpose.codes),
                arg(&transpose.scales),
                arg(&counts),
                i,
                o,
            );
            Some((matrix, outer, [forward, transpose]))
        } else {
            None
        };
        return Ok(Projection {
            i,
            o,
            weight,
            native: packed,
        });
    }

    fn pack_rows(
        &mut self,
        x: &TensorHandle,
        boards: usize,
        rotated: bool,
        draw: Option<&TensorHandle>,
        scan: Option<Scan>,
    ) -> io::Result<(TensorHandle, Pack)> {
        let n = x.shape()[0];
        let (outer, bad) = match scan {
            Some(scan) => scan,
            None => self.scan(x, boards, rotated)?,
        };
        let pack = self.pack(n)?;
        let counts = self.counts(n, 512)?;
        let grid = grid(n / (16 * UNITS))?;
        let units = CubeDim::new_1d(threads(UNITS));
        if let Some(draw) = draw {
            ff_gradients::launch(
                &self.client,
                grid,
                units,
                arg(x),
                arg(&outer),
                arg(&bad),
                arg(draw),
                arg(&pack.codes),
                arg(&pack.scales),
                arg(&counts),
                rotated,
            );
        } else {
            ff_inputs::launch(
                &self.client,
                grid,
                units,
                arg(x),
                arg(&outer),
                arg(&bad),
                arg(&pack.codes),
                arg(&pack.scales),
                arg(&counts),
                rotated,
            );
        }
        return Ok((outer, pack));
    }

    // X's pack from what its producer already did, if anything.
    fn pack_x(
        &mut self,
        x: &TensorHandle,
        boards: usize,
        rotated: bool,
        prior: Option<Prior>,
    ) -> io::Result<(TensorHandle, Pack)> {
        let scan = match prior {
            Some(Prior::Packed(outer, pack)) => return Ok((outer, pack)),
            Some(Prior::Scanned(scan)) => Some(scan),
            None => None,
        };
        return self.pack_rows(x, boards, rotated, None, scan);
    }

    // Returns the FP32 product of `len` values only if `then` keeps it.
    fn product(
        &mut self,
        left: &Pack,
        left_scale: &TensorHandle,
        right: &Pack,
        right_scale: &TensorHandle,
        len: usize,
        depth: usize,
        n: usize,
        rows: usize,
        then: Then,
    ) -> io::Result<Option<TensorHandle>> {
        let boards = left_scale.shape()[0];
        let pair = self.empty::<f32>(boards.strict_mul(2))?;
        let units = CubeDim::new_1d(threads(UNITS));
        ff_factors::launch(
            &self.client,
            grid(boards.div_ceil(UNITS))?,
            units,
            arg(left_scale),
            arg(right_scale),
            arg(&pair),
        );
        let invalid = self.bad(len / 1024)?;
        // Input and output gradients take 256x128 tiles over K128 stages.
        let shared = self.client.properties().hardware.max_shared_memory_size;
        if rows == 0
            && depth.is_multiple_of(512)
            && n.is_multiple_of(128)
            && boards.is_multiple_of(4)
            && shared >= TILED_SHARED
        {
            let tiles = grid(len / 32_768)?;
            let units = CubeDim::new_1d(256);
            let [a, sa, b, sb, pair] = [
                &left.codes,
                &left.scales,
                &right.codes,
                &right.scales,
                &pair,
            ]
            .map(arg);
            let fast = depth < 2048;
            let out = if then.keeps() {
                Some(self.empty::<f32>(len)?)
            } else {
                None
            };
            match then {
                Then::Keep => ff_tiled::launch(
                    &self.client,
                    tiles,
                    units,
                    a,
                    sa,
                    b,
                    sb,
                    pair,
                    arg(out.as_ref().expect("Keep keeps the product")),
                    arg(&invalid),
                    depth,
                    n,
                    fast,
                ),
                Then::Cast(bf16) => {
                    let flags = self.bad(len / 1024)?;
                    ff_tiled_cast::launch(
                        &self.client,
                        tiles,
                        units,
                        a,
                        sa,
                        b,
                        sb,
                        pair,
                        arg(bf16),
                        arg(&invalid),
                        arg(&flags),
                        depth,
                        n,
                        fast,
                    );
                }
                Then::Skip(x, bf16) => {
                    let flags = self.bad(len / 1024)?;
                    ff_tiled_skip::launch(
                        &self.client,
                        tiles,
                        units,
                        a,
                        sa,
                        b,
                        sb,
                        pair,
                        arg(x),
                        arg(bf16),
                        arg(&invalid),
                        arg(&flags),
                        depth,
                        n,
                        fast,
                    );
                }
                Then::Gelu(activation, scan) => {
                    let flags = self.bad(len / 1024)?;
                    let (maxima, failures) = self.partials(1, boards, n)?;
                    ff_tiled_gelu::launch(
                        &self.client,
                        tiles,
                        units,
                        a,
                        sa,
                        b,
                        sb,
                        pair,
                        arg(out.as_ref().expect("Gelu keeps Z")),
                        arg(activation),
                        arg(&invalid),
                        arg(&flags),
                        arg(&maxima),
                        arg(&failures),
                        depth,
                        n,
                        fast,
                    );
                    self.settle(&maxima, &failures, std::slice::from_ref(scan), n)?;
                }
                Then::Reverse(z, activation, dz, scans) => {
                    let flags = self.bad(len / 1024)?;
                    let (maxima, failures) = self.partials(3, boards, n)?;
                    ff_tiled_reverse::launch(
                        &self.client,
                        tiles,
                        units,
                        a,
                        sa,
                        b,
                        sb,
                        pair,
                        arg(z),
                        arg(activation),
                        arg(dz),
                        arg(&invalid),
                        arg(&flags),
                        arg(&maxima),
                        arg(&failures),
                        depth,
                        n,
                        fast,
                    );
                    self.settle(&maxima, &failures, scans, n)?;
                }
            }
            return Ok(out);
        }
        let out = self.empty::<f32>(len)?;
        ff_product::launch(
            &self.client,
            grid(len / 4096)?,
            units,
            arg(&left.codes),
            arg(&left.scales),
            arg(&right.codes),
            arg(&right.scales),
            arg(&pair),
            arg(&out),
            arg(&invalid),
            depth,
            n,
            rows,
        );
        self.then(&out, then)?;
        return Ok(then.keeps().then_some(out));
    }

    // Per-board partial maxima and failures of the tiled producers' scans.
    fn partials(
        &mut self,
        sections: usize,
        boards: usize,
        n: usize,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let parts = sections.strict_mul(boards).strict_mul(n / GROUP);
        return Ok((self.empty::<f32>(parts)?, self.empty::<u32>(parts)?));
    }

    fn settle(
        &mut self,
        maxima: &TensorHandle,
        failures: &TensorHandle,
        scans: &[Scan],
        n: usize,
    ) -> io::Result<()> {
        for (section, (outer, bad)) in scans.iter().enumerate() {
            ff_settle::launch(
                &self.client,
                grid(outer.shape()[0])?,
                CubeDim::new_1d(threads(n / GROUP)),
                arg(maxima),
                arg(failures),
                arg(outer),
                arg(bad),
                section,
                n / GROUP,
            );
        }
        return Ok(());
    }

    // The separate kernel for what becomes of an FP32 product.
    pub(super) fn then(&mut self, y: &TensorHandle, then: Then) -> io::Result<()> {
        let n = y.shape()[0];
        if !n.is_multiple_of(UNITS) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let (rows, units) = (grid(n / UNITS)?, CubeDim::new_1d(threads(UNITS)));
        match then {
            Then::Keep => {}
            Then::Cast(out) => {
                let bad = self.bad(n / UNITS)?;
                let y = input::<f32>(y, n)?;
                ff_cast::launch(&self.client, rows, units, y, arg(out), arg(&bad));
            }
            Then::Skip(x, out) => {
                let bad = self.bad(n / UNITS)?;
                let (x, y) = (input::<u16>(x, n)?, input::<f32>(y, n)?);
                ff_skip::launch(&self.client, rows, units, x, y, arg(out), arg(&bad));
            }
            Then::Gelu(activation, (outer, failures)) => {
                let boards = outer.shape()[0];
                let bad = self.bad(boards)?;
                ff_gelu_scanned::launch(
                    &self.client,
                    grid(boards)?,
                    CubeDim::new_1d(threads(REDUCE)),
                    arg(y),
                    arg(activation),
                    arg(&bad),
                    arg(outer),
                    arg(failures),
                );
            }
            Then::Reverse(z, activation, dz, [active, plain, rotated]) => {
                let boards = active.0.shape()[0];
                let bad = self.bad(boards)?;
                ff_gelu_backward_scanned::launch(
                    &self.client,
                    grid(boards)?,
                    CubeDim::new_1d(threads(REDUCE)),
                    input::<f32>(z, n)?,
                    input::<f32>(y, n)?,
                    arg(activation),
                    arg(dz),
                    arg(&bad),
                    arg(&active.0),
                    arg(&active.1),
                    arg(&plain.0),
                    arg(&plain.1),
                    arg(&rotated.0),
                    arg(&rotated.1),
                );
            }
        }
        return Ok(());
    }

    // Whole 128-column tiles take the staged product (rows may tail); dW
    // takes whole 64x64 tiles. Every Pilot and XL projection qualifies.
    // A dW with less than about 2048 cubes of 64x64 tiles splits its depth
    // into up to sixteen slices, added in slice order by ff_wide_sum.
    pub(crate) fn wide(
        &mut self,
        w: &Projection,
        left: &TensorHandle,
        right: &TensorHandle,
        store: Wide,
        dx: bool,
        dw: bool,
    ) -> io::Result<()> {
        let cols = if dx || dw { w.i } else { w.o };
        let target = match store {
            Wide::Keep(out) | Wide::Cast(out) | Wide::Skip(_, out) | Wide::Gelu(out, _) => out,
            Wide::Reverse(_, _, dz) => dz,
        };
        let cells = target.shape()[0];
        let rows = cells / cols;
        let (tiles, size, stages) = if dw && rows.is_multiple_of(64) && cols.is_multiple_of(64) {
            ((rows / 64).strict_mul(cols / 64), 64, 2)
        } else if !dw && cols.is_multiple_of(128) {
            (rows.div_ceil(128).strict_mul(cols / 128), 128, 2)
        } else {
            return Err(ErrorKind::InvalidInput.into());
        };
        let planes = rows.div_ceil(16).strict_mul(cols / 32);
        let units = CubeDim::new_1d(128);
        let [a, b] = [left, right].map(arg);
        let Wide::Keep(out) = store else {
            if dw {
                return Err(ErrorKind::InvalidInput.into());
            }
            let bad = self.bad(planes)?;
            let flags = self.bad(planes)?;
            let tiles = grid(tiles)?;
            match store {
                Wide::Cast(out) => ff_wide_cast::launch(
                    &self.client,
                    tiles,
                    units,
                    a,
                    b,
                    arg(out),
                    arg(&bad),
                    arg(&flags),
                    w.i,
                    w.o,
                    dx,
                ),
                Wide::Skip(x, out) => ff_wide_skip::launch(
                    &self.client,
                    tiles,
                    units,
                    a,
                    b,
                    input::<u16>(x, cells)?,
                    arg(out),
                    arg(&bad),
                    arg(&flags),
                    w.i,
                    w.o,
                ),
                Wide::Gelu(z, activation) => ff_wide_gelu::launch(
                    &self.client,
                    tiles,
                    units,
                    a,
                    b,
                    arg(z),
                    input::<u16>(activation, cells)?,
                    arg(&bad),
                    arg(&flags),
                    w.i,
                    w.o,
                ),
                Wide::Reverse(z, activation, dz) => ff_wide_reverse::launch(
                    &self.client,
                    tiles,
                    units,
                    a,
                    b,
                    input::<f32>(z, cells)?,
                    input::<u16>(activation, cells)?,
                    arg(dz),
                    arg(&bad),
                    arg(&flags),
                    w.i,
                    w.o,
                ),
                Wide::Keep(_) => {}
            }
            return Ok(());
        };
        let depth = left.shape()[0] / w.o;
        let mut splits = 1;
        while dw && splits < 16 && tiles * splits < 2048 && depth.is_multiple_of(64 * splits) {
            splits *= 2;
        }
        let bad = self.bad(planes.strict_mul(splits))?;
        let parts = if splits > 1 {
            self.empty::<f32>(cells.strict_mul(splits))?
        } else {
            out.clone()
        };
        ff_wide_staged::launch(
            &self.client,
            grid(tiles.strict_mul(splits))?,
            units,
            a,
            b,
            arg(&parts),
            arg(&bad),
            w.i,
            w.o,
            dx,
            dw,
            size,
            stages,
            splits,
        );
        if splits > 1 {
            let bad = self.bad(cells / 128)?;
            ff_wide_sum::launch(
                &self.client,
                grid(cells / 128)?,
                units,
                arg(&parts),
                arg(out),
                arg(&bad),
            );
        }
        return Ok(());
    }

    pub(crate) fn project(
        &mut self,
        x: &TensorHandle,
        w: &Projection,
        rows: usize,
    ) -> io::Result<TensorHandle> {
        let mut out = self.project_shared(x, &[(w, Then::Keep)], rows, None)?;
        let only = out.pop().ok_or(ErrorKind::InvalidData)?;
        return Ok(only);
    }

    // Products of one X pack its rows once, from its producer's prior if given.
    // Returns the FP32 products that are kept.
    pub(crate) fn project_shared(
        &mut self,
        x: &TensorHandle,
        products: &[(&Projection, Then)],
        rows: usize,
        mut prior: Option<Prior>,
    ) -> io::Result<Vec<TensorHandle>> {
        let mut packed = None;
        let mut result = Vec::new();
        for &(w, then) in products {
            w.check(x, rows)?;
            let len = rows.strict_mul(w.o);
            let out = if let Some((_, scale, [weight, _])) = &w.native {
                if packed.is_none() {
                    packed = Some(self.pack_x(x, rows / 64, false, prior.take())?);
                }
                let (outer, pack) = packed.as_ref().expect("X is packed");
                self.product(pack, outer, weight, scale, len, w.i, w.o, 0, then)?
            } else {
                let out = self.empty::<f32>(len)?;
                self.wide(w, x, &w.weight, Wide::after(then, &out)?, false, false)?;
                then.keeps().then_some(out)
            };
            result.extend(out);
        }
        return Ok(result);
    }

    pub(crate) fn project_backward(
        &mut self,
        x: &TensorHandle,
        w: &Projection,
        g: &TensorHandle,
        dw: &TensorHandle,
        step: u32,
        visit: usize,
    ) -> io::Result<TensorHandle> {
        let mut dx = self.shared_backward(x, None, &[(w, g, dw, None, Then::Keep)], step, visit)?;
        let only = dx.pop().ok_or(ErrorKind::InvalidData)?;
        return Ok(only);
    }

    // Products of one X pack its rotated rows for dW once. Returns each kept dX.
    // X may bring its producer's rotated prior and each G its producer's
    // plain and rotated scans.
    pub(crate) fn shared_backward(
        &mut self,
        x: &TensorHandle,
        mut x_prior: Option<Prior>,
        products: &[Backward<'_>],
        step: u32,
        visit: usize,
    ) -> io::Result<Vec<TensorHandle>> {
        let mut rotated = None;
        let mut result = Vec::new();
        for &(w, g, dw, scans, then) in products {
            let rows = x.shape()[0] / w.i;
            w.check(x, rows)?;
            let draw = self.draw(w, g, dw, rows, step, visit)?;
            let [plain, turned] = scans.cloned().map_or([None, None], |s| s.map(Some));
            result.extend(self.input_backward(w, g, rows, draw.as_ref(), plain, then)?);
            let rotation = (&mut rotated, turned, x_prior.take());
            self.weight_backward(x, w, g, dw, draw.as_ref(), rotation)?;
        }
        return Ok(result);
    }

    // The down product's dX meets Z once: one pass rebuilds the BF16
    // activations for dW and stores the BF16 gradient of Z. Natively the
    // producers of G, the activations and dZ also scan what they store.
    pub(crate) fn down_backward(
        &mut self,
        z: &TensorHandle,
        w: &Projection,
        incoming: &TensorHandle,
        dw: &TensorHandle,
        step: u32,
        visit: usize,
    ) -> io::Result<(TensorHandle, Option<[Scan; 2]>)> {
        let n = z.shape()[0];
        let rows = n / w.i;
        let activation = self.empty::<u16>(n)?;
        let dz = self.empty::<u16>(n)?;
        if w.native.is_none() {
            let g = self.cast(incoming)?;
            let draw = self.draw(w, &g, dw, rows, step, visit)?;
            let reverse = Wide::Reverse(z, &activation, &dz);
            self.wide(w, &g, &w.weight, reverse, true, false)?;
            w.check(&activation, rows)?;
            let rotation = (&mut None, None, None);
            self.weight_backward(&activation, w, &g, dw, draw.as_ref(), rotation)?;
            return Ok((dz, None));
        }
        let boards = rows / 64;
        let (g, [plain, turned]) = self.cast_scanned(incoming, boards)?;
        let draw = self.draw(w, &g, dw, rows, step, visit)?;
        let scans = [(); 3].map(|()| self.board_scan(boards));
        let [active, plain_dz, rotated_dz] = scans;
        let scans = [active?, plain_dz?, rotated_dz?];
        let then = Then::Reverse(z, &activation, &dz, &scans);
        self.input_backward(w, &g, rows, draw.as_ref(), Some(plain), then)?;
        w.check(&activation, rows)?;
        let [active, plain_dz, rotated_dz] = scans;
        let rotation = (&mut None, Some(turned), Some(Prior::Scanned(active)));
        self.weight_backward(&activation, w, &g, dw, draw.as_ref(), rotation)?;
        return Ok((dz, Some([plain_dz, rotated_dz])));
    }

    // Natively both products of G use the same draws.
    fn draw(
        &mut self,
        w: &Projection,
        g: &TensorHandle,
        dw: &TensorHandle,
        rows: usize,
        step: u32,
        visit: usize,
    ) -> io::Result<Option<TensorHandle>> {
        input::<u16>(g, rows.strict_mul(w.o))?;
        input::<f32>(dw, w.i.strict_mul(w.o))?;
        let Some((matrix, ..)) = &w.native else {
            return Ok(None);
        };
        let words = draws(self.size, step, *matrix, visit, self.first_root, rows / 64)?;
        return Ok(Some(self.upload(words)?));
    }

    fn input_backward(
        &mut self,
        w: &Projection,
        g: &TensorHandle,
        rows: usize,
        draw: Option<&TensorHandle>,
        scan: Option<Scan>,
        then: Then,
    ) -> io::Result<Option<TensorHandle>> {
        let len = rows.strict_mul(w.i);
        if let (Some((_, scale, [_, transpose])), Some(draw)) = (&w.native, draw) {
            let (sg, pg) = self.pack_rows(g, rows / 64, false, Some(draw), scan)?;
            return self.product(&pg, &sg, transpose, scale, len, w.o, w.i, 0, then);
        }
        let dx = self.empty::<f32>(len)?;
        self.wide(w, g, &w.weight, Wide::after(then, &dx)?, true, false)?;
        return Ok(then.keeps().then_some(dx));
    }

    // `rotation` holds the shared rotated X pack, the producer's rotated
    // scan of G and X's rotated prior, if any.
    fn weight_backward(
        &mut self,
        x: &TensorHandle,
        w: &Projection,
        g: &TensorHandle,
        dw: &TensorHandle,
        draw: Option<&TensorHandle>,
        rotation: (
            &mut Option<(TensorHandle, Pack)>,
            Option<Scan>,
            Option<Prior>,
        ),
    ) -> io::Result<()> {
        let (rotated, g_scan, x_prior) = rotation;
        let (i, o) = (w.i, w.o);
        let len = i.strict_mul(o);
        self.write(dw);
        let Some(draw) = draw else {
            return self.wide(w, g, x, Wide::Keep(dw), false, true);
        };
        let boards = x.shape()[0] / i / 64;
        // dW has a different reduction axis. Rotate both original BF16
        // operands, including G, before taking fresh per-board maxima.
        let (sg, pg) = self.pack_rows(g, boards, true, Some(draw), g_scan)?;
        if rotated.is_none() {
            *rotated = Some(self.pack_x(x, boards, true, x_prior)?);
        }
        let (sx, px) = rotated.as_ref().expect("X is packed");
        let splits = len.strict_mul(boards.min(SPLITS));
        let parts = self.product(&pg, &sg, px, sx, splits, 64, i, o, Then::Keep)?;
        let parts = parts.ok_or(ErrorKind::InvalidData)?;
        let bad = self.bad(len / 32)?;
        ff_merge::launch(
            &self.client,
            grid(len / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            arg(&parts),
            arg(dw),
            arg(&bad),
        );
        return Ok(());
    }

    pub(crate) fn norm(
        &mut self,
        x: &TensorHandle,
        gain: &TensorHandle,
        rows: usize,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let width = gain.shape()[0];
        let (d, h, ..) = self.size.shape();
        if ![d, h].contains(&width) || rows == 0 || rows > 64 * BATCH_ROOTS {
            return Err(ErrorKind::InvalidInput.into());
        }
        let n = rows.strict_mul(width);
        let out = self.empty::<u16>(n)?;
        let inv = self.empty::<f32>(rows)?;
        let bad = self.bad(rows)?;
        ff_norm::launch(
            &self.client,
            grid(rows)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<u16>(x, n)?,
            input::<f32>(gain, width)?,
            arg(&out),
            arg(&inv),
            arg(&bad),
        );
        return Ok((out, inv));
    }

    // `norm` for the X of `w`. Natively whole boards go straight into its
    // pack, plain for Y and dX or rotated for dW; x then stands in for the
    // shape of the rows, which are never stored.
    pub(crate) fn norm_for(
        &mut self,
        x: &TensorHandle,
        gain: &TensorHandle,
        rows: usize,
        w: &Projection,
        rotated: bool,
    ) -> io::Result<(TensorHandle, TensorHandle, Option<Prior>)> {
        if w.native.is_none() {
            let (out, inv) = self.norm(x, gain, rows)?;
            return Ok((out, inv, None));
        }
        let width = gain.shape()[0];
        let (d, h, ..) = self.size.shape();
        if ![d, h].contains(&width) || !rows.is_multiple_of(64) || rows > 64 * BATCH_ROOTS {
            return Err(ErrorKind::InvalidInput.into());
        }
        let n = rows.strict_mul(width);
        let inv = self.empty::<f32>(rows)?;
        let boards = rows / 64;
        let bad = self.bad(boards)?;
        let (outer, failures) = self.board_scan(boards)?;
        let pack = self.pack(n)?;
        let counts = self.counts(n, 512)?;
        ff_norm_packed::launch(
            &self.client,
            grid(boards)?,
            CubeDim::new_1d(threads(REDUCE)),
            input::<u16>(x, n)?,
            input::<f32>(gain, width)?,
            arg(&inv),
            arg(&bad),
            arg(&outer),
            arg(&failures),
            arg(&pack.codes),
            arg(&pack.scales),
            arg(&counts),
            rotated,
        );
        return Ok((x.clone(), inv, Some(Prior::Packed(outer, pack))));
    }

    // BF16 feedback of whole boards with both scans of its packs.
    fn cast_scanned(
        &mut self,
        values: &TensorHandle,
        boards: usize,
    ) -> io::Result<(TensorHandle, [Scan; 2])> {
        let n = values.shape()[0];
        let out = self.empty::<u16>(n)?;
        let bad = self.bad(boards)?;
        let scans = [self.board_scan(boards)?, self.board_scan(boards)?];
        ff_cast_scanned::launch(
            &self.client,
            grid(boards)?,
            CubeDim::new_1d(threads(REDUCE)),
            input::<f32>(values, n)?,
            arg(&out),
            arg(&bad),
            arg(&scans[0].0),
            arg(&scans[0].1),
            arg(&scans[1].0),
            arg(&scans[1].1),
        );
        return Ok((out, scans));
    }

    pub(crate) fn norm_backward(
        &mut self,
        x: &TensorHandle,
        gain: &TensorHandle,
        inv: &TensorHandle,
        dy: &TensorHandle,
        dgain: Option<&TensorHandle>,
    ) -> io::Result<TensorHandle> {
        return self.join_backward(x, gain, inv, &[dy], None, dgain, None);
    }

    // Join up to three input gradients as ((dy0 + dy1) + dy2), add the
    // direct path after the reverse and store its BF16 copy in g if given.
    // Unused bindings repeat a bound input and stay unread.
    pub(crate) fn join_backward(
        &mut self,
        x: &TensorHandle,
        gain: &TensorHandle,
        inv: &TensorHandle,
        dy: &[&TensorHandle],
        direct: Option<&TensorHandle>,
        dgain: Option<&TensorHandle>,
        g: Option<&TensorHandle>,
    ) -> io::Result<TensorHandle> {
        let rows = inv.shape()[0];
        let width = gain.shape()[0];
        let n = rows.strict_mul(width);
        let terms = dy.len();
        if !(1..=3).contains(&terms) {
            return Err(ErrorKind::InvalidInput.into());
        }
        // The input gradients are all FP32 or all BF16.
        let narrow = dy[0].dtype == u16::cube_type();
        for &part in dy {
            if narrow {
                input::<u16>(part, n)?;
            } else {
                input::<f32>(part, n)?;
            }
        }
        if let Some(direct) = direct {
            input::<f32>(direct, n)?;
        }
        if let Some(g) = g {
            input::<u16>(g, n)?;
            self.write(g);
        }
        let parts = [0, terms.min(2) - 1, terms - 1].map(|i| dy[i]);
        let dx = self.empty::<f32>(n)?;
        let units = CubeDim::new_1d(threads(UNITS));
        let shape = (terms, direct.is_some(), g.is_some());
        let Some(dgain) = dgain else {
            let bad = self.bad(rows)?;
            let launch = if narrow {
                ff_norm_backward_narrow::launch
            } else {
                ff_norm_backward::launch
            };
            launch(
                &self.client,
                grid(rows)?,
                units,
                input::<u16>(x, n)?,
                arg(gain),
                arg(inv),
                arg(parts[0]),
                arg(parts[1]),
                arg(parts[2]),
                arg(direct.unwrap_or(inv)),
                arg(&dx),
                arg(g.unwrap_or(x)),
                arg(&bad),
                shape.0,
                shape.1,
                shape.2,
            );
            return Ok(dx);
        };
        // GAIN_LANES cubes each reverse every GAIN_LANES-th row and sum its gain.
        self.write(dgain);
        let partials = self.empty::<f32>(GAIN_LANES.strict_mul(width))?;
        let bad = self.bad(GAIN_LANES)?;
        let launch = if narrow {
            ff_norm_gain_narrow::launch
        } else {
            ff_norm_gain::launch
        };
        launch(
            &self.client,
            grid(GAIN_LANES)?,
            units,
            input::<u16>(x, n)?,
            arg(gain),
            arg(inv),
            arg(parts[0]),
            arg(parts[1]),
            arg(parts[2]),
            arg(direct.unwrap_or(inv)),
            arg(&dx),
            arg(g.unwrap_or(x)),
            arg(&partials),
            arg(&bad),
            shape,
            width / UNITS,
        );
        let bad = self.bad(width)?;
        ff_gain_total::launch(
            &self.client,
            grid(width)?,
            units,
            arg(&partials),
            input::<f32>(dgain, width)?,
            arg(&bad),
        );
        return Ok(dx);
    }

    pub(crate) fn add(
        &mut self,
        left: &TensorHandle,
        right: &TensorHandle,
        out: &TensorHandle,
    ) -> io::Result<()> {
        let n = left.shape()[0];
        if !n.is_multiple_of(UNITS) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let bad = self.bad(n / UNITS)?;
        ff_add::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<f32>(left, n)?,
            input::<f32>(right, n)?,
            input::<f32>(out, n)?,
            arg(&bad),
        );
        return Ok(());
    }

    pub(crate) fn sum(
        &mut self,
        left: &TensorHandle,
        right: &TensorHandle,
    ) -> io::Result<TensorHandle> {
        let out = self.empty::<f32>(left.shape()[0])?;
        self.add(left, right, &out)?;
        return Ok(out);
    }

    // Save x at the caller, plus the reciprocal and FP32 pre-activation here.
    // Rebuild normalized rows and BF16 activations for the two weight gradients.
    pub(crate) fn feed_forward(
        &mut self,
        x: &TensorHandle,
        gain: &TensorHandle,
        up: &Projection,
        down: &Projection,
        rows: usize,
    ) -> io::Result<(TensorHandle, TensorHandle, TensorHandle)> {
        if up.o != up.i.strict_mul(2)
            || (down.i, down.o) != (up.o, up.i)
            || up.native.is_some() != down.native.is_some()
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        let (normalized, inv, prior) = self.norm_for(x, gain, rows, up, false)?;
        let (z, activation, scan) = if down.native.is_some() {
            let activation = self.empty::<u16>(rows.strict_mul(up.o))?;
            let scan = self.board_scan(rows / 64)?;
            let gelu = [(up, Then::Gelu(&activation, &scan))];
            let mut z = self.project_shared(&normalized, &gelu, rows, prior)?;
            let z = z.pop().ok_or(ErrorKind::InvalidData)?;
            (z, activation, Some(Prior::Scanned(scan)))
        } else {
            up.check(&normalized, rows)?;
            let z = self.empty::<f32>(rows.strict_mul(up.o))?;
            let activation = self.empty::<u16>(rows.strict_mul(up.o))?;
            let gelu = Wide::Gelu(&z, &activation);
            self.wide(up, &normalized, &up.weight, gelu, false, false)?;
            (z, activation, None)
        };
        let out = self.empty::<u16>(x.shape()[0])?;
        self.project_shared(&activation, &[(down, Then::Skip(x, &out))], rows, scan)?;
        return Ok((out, inv, z));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_zero_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadWrite, WriteOnly};

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = zero::Zero::new(settings, device, target, BUFFER);
        compile(define_kernel(&kernel).unwrap(), &[WriteOnly]);
        let (settings, device, target) = setup(threads(UNITS));
        let kernel = clear::Clear::new(settings, device, target, BUFFER);
        compile(define_kernel(&kernel).unwrap(), &[WriteOnly]);
        let (settings, device, target) = setup(threads(UNITS));
        let kernel = flag::Flag::new(settings, device, target, BUFFER);
        compile(define_kernel(&kernel).unwrap(), &[ReadWrite]);
    }

    #[test]
    fn addresses_gradient_draws() {
        use Size::{Pilot, Xl};
        let later = draws(Xl, 3, 18, 4, 5, 2).unwrap();
        assert_eq!(later, [0, 2, 3, 18, 3, 5, 3, 6, 3]);
        for (size, step, matrix, visit, expected) in [
            (Pilot, 0, 0, 0, None),
            (Pilot, 1, 0, 1, None),
            (Pilot, 1, 5, 0, Some([0, 2, 1, 5, 0, 0, 1, 1, 1])),
            (Pilot, 2, 6, 0, None),
            (Pilot, 2, 6, 1, Some([0, 2, 2, 6, 1, 0, 2, 1, 2])),
            (Pilot, 42, 17, 3, Some([0, 2, 42, 17, 3, 0, 42, 1, 42])),
            (Pilot, 42, 17, 4, None),
            (Pilot, 1, 18, 0, None),
            (Xl, 1, 0, 0, Some([0, 2, 1, 0, 0, 0, 1, 1, 1])),
            (Xl, 1, 17, 1, None),
            (Xl, 1, 18, 1, Some([0, 2, 1, 18, 0, 0, 1, 1, 1])),
            (Xl, 1, 18, 2, Some([0, 2, 1, 18, 1, 0, 1, 1, 1])),
            (Xl, 1, 65, 3, Some([0, 2, 1, 65, 2, 0, 1, 1, 1])),
            (Xl, 1, 65, 4, Some([0, 2, 1, 65, 3, 0, 1, 1, 1])),
            (Xl, 1, 65, 5, None),
            (Xl, 1, 66, 1, Some([0, 2, 1, 66, 1, 0, 1, 1, 1])),
            (Xl, 1, 77, 0, Some([0, 2, 1, 77, 0, 0, 1, 1, 1])),
            (Xl, 1, 66, 3, Some([0, 2, 1, 66, 3, 0, 1, 1, 1])),
            (Xl, 1, 77, 4, None),
            (Xl, 1, 17, 0, Some([0, 2, 1, 17, 0, 0, 1, 1, 1])),
            (Xl, 1, 0, 1, None),
            (Xl, 1, 78, 0, None),
        ] {
            let words = draws(size, step, matrix, visit, 0, 2).ok();
            assert_eq!(
                words.as_deref(),
                expected.as_ref().map(|v| v.as_slice()),
                "width {} {step} {matrix} {visit}",
                size.shape().0
            );
        }
    }

    #[test]
    fn pads_scratch() {
        for (n, expected) in [
            (1, 1),
            (32, 32),
            (33, 34),
            (63, 64),
            (65, 68),
            (599, 608),
            (1024, 1024),
        ] {
            assert_eq!(padded(n), expected, "{n}");
        }
    }

    #[test]
    fn checks_flat_grids() {
        for (cubes, valid) in [(0, false), (1, true), (1 << 21, true), (1 << 24, false)] {
            assert_eq!(grid(cubes).is_ok(), valid, "{cubes}");
        }
    }

    #[test]
    fn requires_complete_totals() {
        for (words, limit, expected) in [
            (&[0][..], None, Some((false, 0, 0))),
            (&[1], None, Some((true, 0, 0))),
            (&[u32::MAX], None, None),
            (&[], None, None),
            (&[0, 0, 0, 0, 0, 0, 0, 1], None, None),
            (&[1, 2], Some(2), Some((false, 1, 2))),
            (&[0], Some(2), None),
            (&[3, 0], Some(2), None),
            (&[1, 3], Some(2), None),
        ] {
            let result = read_status(u32::as_bytes(words), limit);
            assert_eq!(result.ok(), expected, "{words:?} {limit:?}");
        }
    }
}
