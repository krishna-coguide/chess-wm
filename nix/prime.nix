# `prime`: runs Prime Agent directly on the host (no sandbox), installing it
# first if needed.
#
# Prime Agent's Bedrock provider does not support `aws login` (`login_session`
# in ~/.aws/config) and fails with "No AWS credentials available for Bedrock".
# When the active profile uses it and no credentials are in the environment,
# Prime gets a generated config whose credential_process asks the AWS CLI
# (against the real config) for the session's refreshed keys.
{
  lib,
  writeShellApplication,
  awscli2,
  coreutils,
  tools-update,
}:

writeShellApplication {
  name = "prime";
  runtimeInputs = [
    tools-update
    awscli2
    coreutils
  ];
  text = ''
    prime_bin=$TOOLS_DIR/prime-agent/prime-agent
    [[ -x $prime_bin ]] || tools-update
    [[ -x $prime_bin ]] || { echo "prime: not installed and download failed" >&2; exit 1; }

    if [[ -z ''${AWS_ACCESS_KEY_ID:-}''${AWS_BEARER_TOKEN_BEDROCK:-} ]]; then
      real_config=''${AWS_CONFIG_FILE:-$HOME/.aws/config}
      profile=''${AWS_PROFILE:-default}
      if AWS_CONFIG_FILE=$real_config aws configure get login_session --profile "$profile" >/dev/null 2>&1; then
        region=$(AWS_CONFIG_FILE=$real_config aws configure get region --profile "$profile" 2>/dev/null || true)
        section="profile $profile"
        [[ $profile == default ]] && section=default
        config_dir=''${XDG_RUNTIME_DIR:-/tmp/prime-agent-$(id -u)}/prime-agent
        (umask 077 && mkdir -p "$config_dir")
        config=$config_dir/aws-config
        {
          echo "[$section]"
          printf 'credential_process = env AWS_CONFIG_FILE=%q %q configure export-credentials --profile %q --format process\n' \
            "$real_config" "${lib.getExe awscli2}" "$profile"
          if [[ -n $region ]]; then echo "region = $region"; fi
        } >"$config.tmp"
        mv "$config.tmp" "$config"
        export AWS_CONFIG_FILE=$config
      fi
    fi

    exec "$prime_bin" "$@"
  '';
}
