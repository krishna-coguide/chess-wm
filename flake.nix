{
  description = "chess-wm: a Rust workspace for a chess world model, with its dev shells";

  inputs = {
    # libs/ are git submodules; the package builds from them.
    self.submodules = true;
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    # Rust comes from rust-overlay, not nixpkgs.
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
      ...
    }:
    let
      # One nixpkgs per system, with Rust from rust-overlay.
      pkgsBySystem = nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ] (
        system:
        import nixpkgs {
          inherit system;
          config.allowUnfreePackages = [ "cuda_nvcc" ];
          overlays = [ rust-overlay.overlays.default ];
        }
      );
      forAllSystems = f: nixpkgs.lib.mapAttrs (_: f) pkgsBySystem;

      rustExtensions = {
        extensions = [
          "clippy"
          "rustfmt"
          "rust-src"
          "rust-analyzer"
        ];
      };
      # Stable builds the package and sets the workspace's rust-version; nightly is
      # the default dev shell.
      stable = pkgs: pkgs.rust-bin.stable.latest.minimal.override rustExtensions;
      nightly =
        pkgs: pkgs.rust-bin.selectLatestNightlyWith (toolchain: toolchain.minimal.override rustExtensions);

      mkDevShell =
        pkgs: toolchain:
        let
          tools-update = pkgs.callPackage ./nix/tools-update.nix { };
        in
        pkgs.mkShell {
          packages = with pkgs; [
            # Rust: toolchain, test runner, supply-chain audit, rebuild on change, debugger.
            toolchain
            cargo-nextest
            cargo-audit
            cargo-watch
            gdb
            just

            # Agent tooling: Prime Agent and the Firecrawl CLI.
            tools-update
            (callPackage ./nix/prime.nix { inherit tools-update; })
            (callPackage ./nix/firecrawl.nix { })

            # Shell and repository tools, also inherited by agent tool processes.
            bashInteractive
            coreutils
            git
            ripgrep
            fd
            jq
            curl
            gnugrep
            gnused
            gawk
            findutils
            which
            unzip
            zip
            nixfmt

            # Scripts and data munging.
            duckdb
            python3
            uv
            ruff

            # AWS and GitHub; no credentials are configured.
            awscli2
            ssm-session-manager-plugin # `aws ssm start-session`
            gh
          ];

          # mkShell supplies the C/C++ compiler and make; native crates (ring, aws-lc-sys)
          # also need pkg-config and CMake.
          nativeBuildInputs = with pkgs; [
            pkg-config
            cmake
          ];

          shellHook = ''
            export TOOLS_DIR="''${XDG_DATA_HOME:-$HOME/.local/share}/chess-wm/tools"
            tools-update
            echo "chess-wm: $(rustc --version); run 'prime' to start Prime Agent"
          '';

          env = {
            RUST_SRC_PATH = "${toolchain}/lib/rustlib/src/rust/library";
            # uv uses the shell's Python, never a downloaded one.
            UV_PYTHON_DOWNLOADS = "never";
            # gh: no update nags.
            GH_NO_UPDATE_NOTIFIER = "1";
          };
        };
    in
    {
      nixosConfigurations.calypso-gpu = nixpkgs.lib.nixosSystem {
        modules = [ ./nix/gpu.nix ];
      };

      devShells = forAllSystems (
        pkgs:
        let
          nightlyShell = mkDevShell pkgs (nightly pkgs);
        in
        {
          default = nightlyShell;
          nightly = nightlyShell;
          stable = mkDevShell pkgs (stable pkgs);
        }
      );

      packages = forAllSystems (
        pkgs:
        let
          rust = stable pkgs;
          rustPlatform = pkgs.makeRustPlatform {
            cargo = rust;
            rustc = rust;
          };
          src = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [
              ./Cargo.toml
              ./Cargo.lock
              ./crates
              ./libs
            ];
          };
          cargoLock.lockFile = ./Cargo.lock;
          inherit (pkgs.lib.importTOML ./crates/chess-wm/Cargo.toml) package;
        in
        {
          default = rustPlatform.buildRustPackage {
            pname = package.name;
            inherit (package) version;
            inherit src cargoLock;
            cargoBuildFlags = [
              "-p"
              package.name
            ];
            # `just check` runs the tests; the package build does not repeat them.
            doCheck = false;
            meta.mainProgram = package.name;
          };
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isx86_64 {
          calypso-sm120 = pkgs.callPackage ./nix/calypso.nix {
            inherit rustPlatform src cargoLock;
            cuda_nvcc = pkgs.cudaPackages_12_8.cuda_nvcc;
          };
        }
      );

      checks = nixpkgs.lib.mapAttrs (_: packages: { inherit (packages) default; }) self.packages;

      formatter = forAllSystems (pkgs: pkgs.nixfmt);
    };
}
