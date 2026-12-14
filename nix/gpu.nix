{ modulesPath, pkgs, ... }:
{
  imports = [
    (modulesPath + "/virtualisation/amazon-image.nix")
    ./xl.nix
  ];
  nixpkgs.hostPlatform = "x86_64-linux";
  system.stateVersion = "26.05";

  nixpkgs.config.allowUnfreePackages = [ "nvidia-x11" ];
  services.xserver.videoDrivers = [ "nvidia" ];
  hardware.graphics.enable = true;
  virtualisation.amazon-init.enable = false;
  hardware.nvidia = {
    open = true;
    nvidiaSettings = false;
    videoAcceleration = false;
  };
  environment.systemPackages = [ pkgs.awscli2 ];
}
