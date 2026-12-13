# `tools-update`: keeps Prime Agent on its latest GitHub release in $TOOLS_DIR
# (set by the dev shell). The dev shell runs it on entry: one request, a
# download only when the release tag changed, and offline keeps what is there.
# The release is prebuilt and runs through nix-ld.
{
  stdenv,
  writeShellApplication,
  coreutils,
  curl,
  gnutar,
  gzip,
}:

let
  arch = if stdenv.hostPlatform.isx86_64 then "x64" else "arm64";
in
writeShellApplication {
  name = "tools-update";
  runtimeInputs = [
    coreutils
    curl
    gnutar
    gzip
  ];
  text = ''
    mkdir -p "$TOOLS_DIR"
    cd "$TOOLS_DIR"

    # update NAME REPO ASSET  ({v} in ASSET is replaced by the version)
    update() {
      local name=$1 repo=$2 tag asset
      tag=$(curl -fsSI --max-time 5 -o /dev/null -w '%{redirect_url}' "https://github.com/$repo/releases/latest") || return 0
      tag=''${tag##*/}
      [[ -n $tag && $tag != "$(cat "$name/.version" 2>/dev/null)" ]] || return 0
      asset=''${3//\{v\}/''${tag#v}}
      rm -rf "$name.new" && mkdir "$name.new"
      if curl -fsSL --max-time 300 -o "$name.new/$asset" "https://github.com/$repo/releases/download/$tag/$asset"; then
        tar xzf "$name.new/$asset" -C "$name.new" && rm "$name.new/$asset"
        echo "$tag" >"$name.new/.version"
        rm -rf "$name" && mv "$name.new" "$name"
        echo "tools-update: $name $tag" >&2
      else
        rm -rf "$name.new"
      fi
    }

    update prime-agent PrimeIntellect-ai/prime-agent "prime-agent-{v}-linux-${arch}.tar.gz"
  '';
}
