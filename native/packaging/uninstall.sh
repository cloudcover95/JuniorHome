#!/bin/sh
# Remove the JuniorHome app but keep user data
# (~/.config/juniorhome, ~/.local/share/juniorhome, ~/.local/state/juniorhome).
set -e
if [ "$(id -u)" -ne 0 ]; then echo "Run with sudo: sudo juniorhome-uninstall" >&2; exit 1; fi
dpkg --remove juniorhome
echo "JuniorHome removed. Your data in ~/.config/juniorhome, ~/.local/share/juniorhome and ~/.local/state/juniorhome was kept."
