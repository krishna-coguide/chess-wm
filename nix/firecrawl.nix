# `firecrawl`: Firecrawl's CLI, built from its pinned source and aimed at the
# self-hosted Firecrawl on the EC2 host `firecrawl` (dev subnet, port 3002),
# which needs no API key. FIRECRAWL_API_URL in the environment points it
# elsewhere. Self-update, update checks, telemetry and feedback reports are off.
{
  stdenvNoCC,
  fetchFromGitHub,
  fetchPnpmDeps,
  makeWrapper,
  nodejs,
  pnpm_10_latest,
  pnpmConfigHook,
}:

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "firecrawl-cli";
  version = "1.30.0";

  src = fetchFromGitHub {
    owner = "firecrawl";
    repo = "cli";
    tag = "v${finalAttrs.version}";
    hash = "sha256-WIICx/oyhRD76kI6uUiSIwpVs1YH6HBPMGWuVcxVr54=";
  };

  pnpmDeps = fetchPnpmDeps {
    inherit (finalAttrs) pname version src;
    pnpm = pnpm_10_latest;
    fetcherVersion = 4;
    hash = "sha256-Sh4KRAB4UhEZzj4nMJ9kUMd/gmNV0rMgtcsbgKkPzCw=";
  };

  # Its search sends cloud-only fields (Alexandria tool discovery: toolDetail,
  # domainTools, an `alexandria` source) that a self-hosted server rejects;
  # send them only when asked for.
  postPatch = ''
    substituteInPlace src/commands/search.ts \
      --replace-fail "searchParams.toolDetail = options.toolDetail ?? 'compact';" \
        "if (options.toolDetail) searchParams.toolDetail = options.toolDetail;" \
      --replace-fail "!!getApiKey(options.apiKey) && !requestedSources" \
        "false && !requestedSources" \
      --replace-fail "searchParams.domainTools =" "const domainTools =" \
      --replace-fail "if (options.highlights !== undefined) {" \
        "if (domainTools) searchParams.domainTools = true; if (options.highlights !== undefined) {"
  '';

  nativeBuildInputs = [
    nodejs
    pnpmConfigHook
    pnpm_10_latest
    makeWrapper
  ];

  buildPhase = ''
    runHook preBuild
    pnpm run build
    pnpm prune --prod --ignore-scripts
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p $out/lib/firecrawl-cli
    cp -r dist node_modules package.json $out/lib/firecrawl-cli/
    makeWrapper ${nodejs}/bin/node $out/bin/firecrawl \
      --add-flags $out/lib/firecrawl-cli/dist/launcher.js \
      --set-default FIRECRAWL_API_URL http://172.31.143.107:3002 \
      --set FIRECRAWL_NO_UPDATE_CHECK 1 \
      --set FIRECRAWL_NO_AUTO_UPDATE 1 \
      --set FIRECRAWL_NO_TELEMETRY 1 \
      --set FIRECRAWL_NO_SEARCH_FEEDBACK 1 \
      --set FIRECRAWL_NO_ENDPOINT_FEEDBACK 1
    runHook postInstall
  '';

  meta.mainProgram = "firecrawl";
})
