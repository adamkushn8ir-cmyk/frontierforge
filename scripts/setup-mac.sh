#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "Checking your Mac..."

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This helper is made for macOS. You can still use dotnet build on Windows or Linux."
  exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "This version of TorchSharp needs an Apple Silicon Mac (M1, M2, M3, M4, or newer)."
  echo "Intel Macs are not supported by the current TorchSharp package."
  exit 1
fi

if ! command -v dotnet >/dev/null 2>&1; then
  echo "The .NET SDK is missing. Install the .NET 10 SDK for macOS Arm64, then run this file again."
  exit 1
fi

echo "Restoring the project packages..."
dotnet restore FrontierForge.sln

echo "Building FrontierForge..."
dotnet build FrontierForge.sln -c Debug --no-restore

echo "Running the setup check..."
dotnet run --project src/FrontierForge --no-build -- doctor

echo
echo "Success! FrontierForge is ready."
echo "Next, run: ./scripts/run-mac-demo.sh"
