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
in
rustPlatform.buildRustPackage {
  pname = "calypso-sm120";
  inherit (package) version;
  inherit src cargoLock cargoTestFlags;
  buildFeatures = [ "cuda" ];
  cargoBuildFlags = cargoTestFlags ++ [
    "--example"
    "train"
  ];
  checkFlags = [ "--show-output" ];
  nativeBuildInputs = [
    autoPatchelfHook
    makeWrapper
  ];
  buildInputs = [ stdenv.cc.cc.lib ];
  env = {
    CUDARC_CUDA_VERSION = "12080";
    TRACEL_LLVM_BUNDLER_SKIP_CHECKSUM_DOWNLOAD = "1";
  };
  preBuild = ''
    export HOME="$TMPDIR/home" XDG_DATA_HOME="$TMPDIR/data" CARGO_HOME="$TMPDIR/cargo"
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
    install -Dm644 "$CUBECL_DEBUG_PLIRON"/center_scores_*/nvptx.ptx "$out/share/center_scores.ptx"
    test -s "$out/share/center_scores.ptx"
    for dir in "$CUBECL_DEBUG_PLIRON"/ff_* "$CUBECL_DEBUG_PLIRON"/attn_*; do
      install -Dm644 "$dir/nvptx.ptx" "$out/share/''${dir##*/}.ptx"
      test -s "$out/share/''${dir##*/}.ptx"
    done
    install -Dm755 "$testbin" "$out/libexec/calypso-compute-tests"
    test -s "$out/libexec/calypso-compute-tests"
    wrapProgram "$out/libexec/calypso-compute-tests" --set CUDA_PATH ${cuda_nvcc}
    install -Dm755 target/x86_64-unknown-linux-gnu/release/examples/train "$out/bin/train"
    test -s "$out/bin/train"
    wrapProgram "$out/bin/train" --set CUDA_PATH ${cuda_nvcc}
    runHook postInstall
  '';
}
