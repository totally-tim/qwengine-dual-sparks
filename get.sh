#!/usr/bin/env bash
# One-line install:
#   curl -fsSL https://raw.githubusercontent.com/totally-tim/qwengine-dual-sparks/main/get.sh | bash
# Opens the single-GPU setup menu. For a pair of Sparks, follow the two-rank launch in README.md.
# Everything happens inside main, which runs only once this whole file has been downloaded.
set -euo pipefail

main() {
  local project=totally-tim/qwengine-dual-sparks
  local dir="${QWENGINE_DIR:-$HOME/${project##*/}}"

  if [[ "$(uname -s)" != Linux || ( "$(uname -m)" != x86_64 && "$(uname -m)" != aarch64 ) ]]; then
    echo "This installer needs Linux x86_64 or aarch64 with an NVIDIA Blackwell GPU (RTX 5090 sm_120a or DGX Spark GB10 sm_121a)." >&2
    exit 1
  fi
  if ! command -v git >/dev/null; then
    echo "git is required. Install it (sudo apt install git, sudo dnf install git or sudo pacman -S git), then run this again." >&2
    exit 1
  fi

  if [[ -e "$dir" ]]; then
    local origin
    origin="$(git -C "$dir" config --get remote.origin.url 2>/dev/null || true)"
    origin=${origin%/}
    case "${origin%.git}" in
      "https://github.com/$project"|"git@github.com:$project"|"ssh://git@github.com/$project") ;;
      *) origin="" ;;
    esac
    if [[ -z "$origin" || -n "$(git -C "$dir" rev-parse --show-prefix)" ]]; then
      echo "Set QWENGINE_DIR to a new path or a checkout of $project. Found a different directory at $dir." >&2
      exit 1
    fi
    echo "Using the checkout already in $dir (menu option 4 updates it)."
  else
    echo "Cloning $project to $dir ..."
    git clone --quiet "https://github.com/$project.git" "$dir"
  fi

  # Piped into bash, standard input is this script, not the keyboard: give the menu the terminal.
  if ! { true </dev/tty; } 2>/dev/null; then
    printf 'No terminal for the menu. Run it yourself:\n  cd %q && bash setup.sh\n' "$dir"
    exit 0
  fi
  cd "$dir"
  exec bash setup.sh </dev/tty
}

main "$@"
