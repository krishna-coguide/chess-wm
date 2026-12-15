{ lib, pkgs, ... }:
let
  root = "/var/lib/calypso-xl";
  data = "/data/calypso-xl/data";
  attempts = "saves/[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]";
  script =
    name: text:
    pkgs.writeShellApplication {
      name = "calypso-xl-${name}";
      runtimeInputs = with pkgs; [
        coreutils
        gawk
        awscli2
        zstd
      ];
      inherit text;
    };

  # Only a sealed cursor can advance the window. Check paths before using
  # run.list as root, including on a tick before the trainer has started.
  # Keep the current and next file of every pool weighted in POOLS (every
  # listed pool without POOLS).
  window = ''
    install -d -m 0700 ${data} ${data}/heldout
    cd ${data}
    cursor=/dev/null
    saves=(${root}/run/${attempts})
    if [[ -d ''${saves[0]} ]]; then
      cursor=''${saves[-1]}/cursor
      [[ -s $cursor ]] || exit 65
    fi
    files=$(awk -v pools="''${POOLS-}" '
      BEGIN {
        n = split(pools, p, ",")
        for (i = 1; i <= n; i++) { split(p[i], w, ":"); weight[w[1]] = w[2] }
      }
      FILENAME == ARGV[1] { at[$1] = $2; line[$1] = $3; next }
      $1 == "end" { next }
      $1 == "heldout" && $2 ~ /^S[1-9][0-9]*$/ && $3 ~ /^[a-z0-9]+$/ {
        print "keep", "heldout/" $2 "-" $3 ".uci", $2 "/validation-" $3 ".uci.zst"
        next
      }
      $1 !~ /^S[1-9][0-9]*$/ || $2 !~ /^train-[0-9]{4}\.uci$/ { exit 65 }
      {
        s = $1
        path = s "/" $2
        if ((s in at) && !(s in past)) {
          if ($2 != at[s]) { print "drop", path; next }
          past[s] = 1
          if (line[s] == $3) { print "drop", path; next }
        }
        if ((pools == "" || weight[s] > 0) && ++needed[s] <= 2) print "keep", path, path ".zst"
      }
      END { for (s in at) if (!(s in past)) exit 65 }
    ' "$cursor" ${root}/run.list)
  '';
  run = script "run" ''
    ${window}
    while read -r action file _; do
      [[ $action == keep && -f $file ]] || continue
      if ! read -r digest _ 2>/dev/null < "$file.sha256" || ! [[ $digest =~ ^[a-f0-9]{64}$ ]] ||
        ! printf '%s  %s\n' "$digest" "$file" | sha256sum -c --status; then
        touch "$file.bad"
        exit 65
      fi
    done <<< "$files"
    cd ${root}/run
    [[ -f go ]] || exit 0
    /nix/var/nix/profiles/calypso-train/bin/train xl run ${root}/run.list ${data} \
      "$MULTIPLIER" "$PASS_ROOTS" "$UPDATE_MOVES" ''${DEPTHS:+"depths=$DEPTHS"} ''${POOLS:+"pools=$POOLS"} \
      ''${QKCLIP:+"qkclip=$QKCLIP"} ''${SKIPNORM:+"skipnorm=$SKIPNORM"} ''${SPHERE:+"sphere=$SPHERE"} \
      ''${ALLDEPTHS:+"alldepths=$ALLDEPTHS"} env=${root}/env
    if [[ $(awk 'NR == 1 { print $1 }' status) == complete ]]; then rm -f go; fi
  '';
  alert = script "alert" ''
    rm -f go
    echo "paused: ''${MONITOR_SERVICE_RESULT:-failed}" > status.new
    mv status.new status
    ${pkgs.systemd}/bin/systemctl start --no-block calypso-xl-upload
  '';

  transfer = ''
    [[ $BUCKET =~ ^s3://[a-zA-Z0-9._/-]+$ ]]
    copy() {
      aws s3 cp --only-show-errors "$@" >/dev/null 2>&1 || { echo 'bucket copy failed' >&2; exit 1; }
    }
  '';
  prefetch = script "prefetch" ''
    [[ -f ${root}/run.list ]] || exit 0
    ${window}
    ${transfer}
    [[ $CAP_GB =~ ^[1-9][0-9]+$ ]] && (( CAP_GB >= 10 )) || exit 1
    trap 'rm -rf .fetch' EXIT
    fetch() {
      local file=$1 key=$2 digest
      mkdir -p "''${file%/*}"
      for try in 1 2; do
        rm -rf .fetch
        mkdir .fetch
        read -r free used < <(df -B1 --output=avail,pcent . | tail -1)
        if (( free <= 100*1024**3 || ''${used%\%} >= 90 || free < (CAP_GB+4)*1024**3 )); then
          echo 'prefetch: disk' >&2
          exit 1
        fi
        copy "$BUCKET/''${key%/*}/report" .fetch/report
        digest=$(awk -v name="''${key##*/}" '$1 == "file" && $2 == name { print $3 }' .fetch/report)
        copy "$BUCKET/$key" .fetch/archive
        if [[ $digest =~ ^[a-f0-9]{64}$ ]] &&
          printf '%s  .fetch/archive\n' "$digest" | sha256sum -c --status &&
          zstd -dc --no-pass-through < .fetch/archive 2>/dev/null | tee .fetch/plain.part | sha256sum > "$file.sha256" &&
          sha256sum -c --status "$file.sha256" < .fetch/plain.part; then
          sync .fetch/plain.part "$file.sha256"
          mv -T --no-copy --update=none-fail .fetch/plain.part "$file"
          return
        fi
        echo "prefetch: bad archive (try $try)" >&2
      done
      touch "$file.bad"
      exit 65
    }
    while read -r action file _; do
      if [[ $action == drop ]]; then rm -f "$file" "$file.sha256"; fi
    done <<< "$files"
    while read -r action file key; do
      if [[ $action == keep && ! -e $file && ! -e $file.bad ]]; then
        fetch "$file" "$key"
      fi
    done <<< "$files"
  '';

  lag = script "lag" ''
    cd ${root}/run
    markers=(${attempts}/.uploaded)
    last=''${markers[-1]}
    if [[ -f $last ]]; then
      echo "uploaded: $(basename "''${last%/*}") $(date -ur "$last" -Iseconds)"
    else
      echo 'uploaded: none'
    fi
  '';
  upload = script "upload" ''
    shopt -s nullglob
    saves=(${attempts})
    for ((i=0; i<''${#saves[@]}-3; i++)); do
      save=''${saves[i]}
      if [[ -f $save/.uploaded ]]; then rm -f "$save/state"; fi
    done
    free=$(df -B1 --output=avail . | tail -1)
    if (( free < 2200000000 + 5*1024**3 )); then touch disk-low; else rm -f disk-low; fi
    ${lib.getExe lag} > lag

    ${transfer}
    [[ $PREFIX =~ ^[a-zA-Z0-9_-][a-zA-Z0-9._/-]*$ ]]
    remote=$BUCKET/$PREFIX
    publish() {
      local save=$1 attempt digest slot id hash target="" oldest=""
      attempt=$(basename "$save")
      for file in loss.csv heldout.csv cursor; do
        copy "$save/$file" "$remote/csv/$attempt/$file"
      done
      if [[ -f $save/kept ]]; then copy "$save/state" "$remote/kept/$attempt/state"; fi
      digest=$(sha256sum < "$save/state" | awk '{print $1}')
      # List and copy only indexes. An absent object leaves no file;
      # a failed list or read aborts rather than guessing a slot is empty.
      rm -rf .slots
      copy "$remote/" .slots --recursive --exclude '*' --include 'slot-[012]/index'
      for slot in slot-0 slot-1 slot-2; do
        if [[ ! -e .slots/$slot/index ]]; then
          target=$slot
          oldest=
          continue
        fi
        read -r id hash < ".slots/$slot/index"
        [[ $id =~ ^[0-9]{10}$ && $hash =~ ^[a-f0-9]{64}$ ]]
        if [[ $id == "$attempt" && $hash == "$digest" ]]; then return; fi
        [[ $id < $attempt ]]
        if [[ -z $target || $id < $oldest ]]; then target=$slot; oldest=$id; fi
      done
      echo "$attempt $digest" > .slots-index
      copy "$save/state" "$remote/$target/state"
      copy .slots-index "$remote/$target/index"
    }
    for save in "''${saves[@]}"; do
      [[ ! -f $save/.uploaded ]] || continue
      publish "$save"
      touch "$save/.uploaded"
      sync "$save/.uploaded" "$save"
      ${lib.getExe lag} > lag
    done
    if [[ -f status ]]; then
      cat status lag > .status
      copy .status "$remote/status"
    fi
    # The trainer replaces loss.live at each save; copy a snapshot.
    if cp loss.live .live 2>/dev/null; then copy .live "$remote/live/loss.csv"; fi
  '';

  service = {
    WorkingDirectory = "${root}/run";
    UMask = "0077";
    LimitCORE = 0;
  };
  job = app: unitConfig: {
    unitConfig = {
      ConditionPathExists = "${root}/env";
    }
    // unitConfig;
    serviceConfig = service // {
      Type = "oneshot";
      EnvironmentFile = "${root}/env";
      ExecStart = lib.getExe app;
    };
  };
  timer = {
    wantedBy = [ "timers.target" ];
    timerConfig.OnCalendar = "*:0/10";
  };
in
{
  environment.systemPackages = [
    lag
    pkgs.zstd
    pkgs.time
  ];
  systemd.tmpfiles.rules = [
    "d ${root} 0700 root root"
    "d ${root}/run 0700 root root"
    "d ${root}/run/saves 0700 root root"
  ];
  systemd.services.calypso-xl = {
    wantedBy = [ "multi-user.target" ];
    unitConfig = {
      RequiresMountsFor = "/data";
      ConditionPathExists = "${root}/run/go";
      StartLimitIntervalSec = "1d";
      StartLimitBurst = 3;
      OnFailure = "calypso-xl-alert.service";
    };
    environment.LD_LIBRARY_PATH = "/run/opengl-driver/lib";
    serviceConfig = service // {
      EnvironmentFile = "${root}/env";
      ExecStart = lib.getExe run;
      Restart = "on-failure";
      RestartSec = 60;
      RestartMode = "direct";
      RestartPreventExitStatus = 65;
    };
  };
  systemd.services.calypso-xl-alert.serviceConfig = service // {
    Type = "oneshot";
    ExecStart = lib.getExe alert;
  };
  systemd.services.calypso-xl-prefetch = job prefetch { RequiresMountsFor = "/data"; };
  systemd.services.calypso-xl-upload = job upload { };
  systemd.timers.calypso-xl-prefetch = timer;
  systemd.timers.calypso-xl-upload = timer;
  # Saves appear by rename from saves/.staging, so a new save starts an
  # upload at once. The timer retries failed copies, uploads a save sealed
  # while another upload ran, and refreshes status.
  systemd.paths.calypso-xl-upload = {
    wantedBy = [ "multi-user.target" ];
    pathConfig.PathChanged = "${root}/run/saves";
  };
}
