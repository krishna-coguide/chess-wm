{
  rustPlatform,
  src,
  cargoLock,
  fetchurl,
  cuda_nvcc,
  autoPatchelfHook,
  makeWrapper,
  stdenv,
  lib,
  writeShellApplication,
  fastchess,
  gawk,
  stockfish,
}:

let
  inherit (lib.importTOML ../crates/calypso-compute/Cargo.toml) package;
  release = "23.1.0-4";
  url = "https://github.com/tracel-ai/tracel-llvm/releases/download/v${release}";
  archive = fetchurl {
    url = "${url}/linux-x64.tar.xz";
    hash = "sha256-w5S7GxCseF8W09ktaIqTQ7qGn3IOnPnKPxq/L0AfFl8=";
  };
  checksums = fetchurl {
    url = "${url}/linux-x64.checksums.json";
    hash = "sha256-V3gLlscC0qxZXFLaYZYVSUUGSLjRj1uBt6HQavqDaC0=";
  };
  cargoTestFlags = [
    "--locked"
    "-p"
    package.name
    "--lib"
  ];
  # UCI_Elo is calibrated at 120s+1s (Stockfish wiki, UCI_Elo). XL's 120 s per
  # move never binds: it plays each move without search. An engine that dies
  # mid-move loses that game after at most 120 s instead of stalling the
  # match, and -recover restarts it for the next game.
  match = writeShellApplication {
    name = "match";
    runtimeInputs = [
      fastchess
      gawk
    ];
    text = ''
      if (( $# < 4 || $# > 7 )) || [[ ! $2 =~ ^[1-8]$ ]]; then
        echo 'usage: match STATE VISITS ELO PAIRS [BOOK [CONCURRENCY [TC]]]' >&2
        exit 64
      fi
      state=$1 depth=$2 elo=$3 pairs=$4 book=''${5:-} concurrency=''${6:-6} tc=''${7:-120+1}
      openings=()
      if [[ -n $book ]]; then
        openings=(-openings "file=$book" format=pgn)
      fi
      calypso=calypso-xl-v$depth status=0
      fastchess -engine name="$calypso" cmd="''${0%/*}/train" args="uci $state $depth" st=120 \
        -engine name="stockfish-$elo" cmd=${lib.getExe stockfish} tc="$tc" option.Threads=1 \
        option.Hash=16 option.UCI_LimitStrength=true option.UCI_Elo="$elo" \
        "''${openings[@]}" -rounds "$pairs" -concurrency "$concurrency" \
        -pgnout file=match.pgn -log file=match.log level=info engine=true \
        -startup-ms 600000 -autosaveinterval 0 -recover || status=$?
      # fastchess ends match.log with Timeouts and Crashed (disconnects and
      # stalls) per player that had either.
      awk -v name="$calypso" '$NF == name && /Player:/ { p = 1; next }
        p && /Timeouts:/ { t = $NF } p && /Crashed:/ { c = $NF; p = 0 }
        END { printf "match: calypso crashes=%d time_losses=%d\n", c, t }' match.log || true
      exit "$status"
    '';
  };
  environment = ''
    export HOME="$TMPDIR/home" XDG_DATA_HOME="$TMPDIR/data" CARGO_HOME="$TMPDIR/cargo"
  '';
  common = {
    inherit (package) version;
    inherit cargoLock;
    buildFeatures = [ "cuda" ];
    cargoBuildFlags = cargoTestFlags ++ [
      "--example"
      "train"
    ];
    nativeBuildInputs = [
      autoPatchelfHook
      makeWrapper
    ];
    buildInputs = [ stdenv.cc.cc.lib ];
    env = {
      CUDARC_CUDA_VERSION = "12080";
      TRACEL_LLVM_BUNDLER_SKIP_CHECKSUM_DOWNLOAD = "1";
    };
  };
  deps = rustPlatform.buildRustPackage (
    common
    // {
      pname = "calypso-sm120-deps";
      src = lib.fileset.toSource {
        root = ../.;
        fileset = lib.fileset.unions [
          ../Cargo.toml
          ../Cargo.lock
          ../libs
          (lib.fileset.difference ../crates ../crates/calypso-compute)
          ../crates/calypso-compute/Cargo.toml
        ];
      };
      doCheck = false;
      preBuild = environment + ''
        # Resolve the same dev-dependencies without depending on the real sources.
        mkdir -p crates/${package.name}/src crates/${package.name}/examples
        touch crates/${package.name}/src/lib.rs
        echo 'fn main() {}' > crates/${package.name}/examples/train.rs

        mkdir -p "$HOME/.cache/tracel"
        cache="$HOME/.cache/tracel/tracel-llvm-${release}"
        ln -s ${archive} "$cache-linux-x64.tar.xz"
        ln -s ${checksums} "$cache-linux-x64.checksums.json"

        # Let the bundler verify and install LLVM before fixing its ELF loader for Nix.
        installer="$NIX_BUILD_TOP/installer"
        cp -RL "$cargoDeps/tracel-llvm-bundler-${release}" "$installer"
        chmod -R u+w "$installer"
        cp Cargo.lock "$installer/Cargo.lock"
        cargo check --offline -j "$NIX_BUILD_CORES" --manifest-path "$installer/Cargo.toml" \
          --config "patch.crates-io.log.path='$PWD/libs/log'"
        llvm="$XDG_DATA_HOME/tracel/tracel-llvm-${release}"
        test -f "$llvm/.tracel-llvm-installed"
        autoPatchelf "$llvm/bin/llvm-config"
        "$llvm/bin/llvm-config" --link-static --version --targets-built --cxxflags --system-libs
      '';
      postBuild = ''
        cargo check --frozen --release --target x86_64-unknown-linux-gnu -j "$NIX_BUILD_CORES" \
          -p ${package.name} --features cuda --lib --example train
      '';
      installPhase = ''
        runHook preInstall
        cargo clean --frozen -p ${package.name} --target x86_64-unknown-linux-gnu --release
        mkdir -p "$out"
        # The pinned LLVM archive ships aliases for lld but no lld binary.
        rm "$llvm/bin/ld64.lld" "$llvm/bin/lld-link"
        mv target "$XDG_DATA_HOME" "$out/"
        runHook postInstall
      '';
    }
  );
in
rustPlatform.buildRustPackage (
  common
  // {
    pname = "calypso-sm120";
    inherit src cargoTestFlags;
    checkFlags = [ "--show-output" ];
    prePatch = ''
      # The vendor copy gets fresh timestamps, newer than the cached Cargo fingerprints.
      find "$cargoDepsCopy" -exec touch -r "$cargoDeps/Cargo.lock" {} +
    '';
    preBuild = environment + ''
      cp -r --preserve=timestamps ${deps}/target .
      chmod -R u+w target
      ln -s ${deps}/data "$XDG_DATA_HOME"
    '';
    preCheck = ''
      cargo clippy --frozen --release --target x86_64-unknown-linux-gnu -j "$NIX_BUILD_CORES" \
        -p ${package.name} --features cuda --all-targets -- -D warnings
      export CUDA_PATH=${cuda_nvcc}
      test -s "$CUDA_PATH/nvvm/libdevice/libdevice.10.bc"
      CUBECL_DEBUG_PLIRON=$(mktemp -d)
      export CUBECL_DEBUG_PLIRON
    '';
    postCheck = ''
      testbin=$(find target/x86_64-unknown-linux-gnu/release -type f -name 'calypso_compute-*' -executable)
      echo "$testbin"
      patchelf --print-interpreter "$testbin"
      patchelf --print-needed "$testbin"
      patchelf --print-rpath "$testbin"
      export testbin
    '';
    installPhase = ''
      runHook preInstall
      for dir in "$CUBECL_DEBUG_PLIRON"/*; do
        install -Dm644 "$dir/nvptx.ptx" "$out/share/''${dir##*/}.ptx"
        test -s "$out/share/''${dir##*/}.ptx"
      done
      mv "$out/share"/center_scores_*.ptx "$out/share/center_scores.ptx"
      install -Dm755 "$testbin" "$out/libexec/calypso-compute-tests"
      test -s "$out/libexec/calypso-compute-tests"
      wrapProgram "$out/libexec/calypso-compute-tests" --set CUDA_PATH ${cuda_nvcc}
      install -Dm755 target/x86_64-unknown-linux-gnu/release/examples/train "$out/bin/train"
      test -s "$out/bin/train"
      wrapProgram "$out/bin/train" --set CUDA_PATH ${cuda_nvcc}
      install -Dm755 ${lib.getExe match} "$out/bin/match"
      runHook postInstall
    '';
  }
)
