#!/usr/bin/env bash
# Build the unmodified reference in a private directory. No checkout or install.
set -euo pipefail
cd "$(dirname "$0")"
rev=728f25be9a086c530cfaed82836b3da0036dc1db
dir=native
mkdir -p "$dir/vc/core/util"
get_ref(){
    local item=$1 to=$2 expected=$3
    if [[ ! -f "$to" ]]; then
        curl -q -fsSL --max-time 45 "https://raw.githubusercontent.com/ScrollPrize/villa/$rev/volume-cartographer/$item" -o "$to"
    fi
    printf '%s  %s\n' "$expected" "$to" | sha256sum -c -
}
get_ref core/include/vc/core/util/InpaintSurface.hpp "$dir/vc/core/util/InpaintSurface.hpp" cd3e9812d0858eb04b46f1b2bbcb4a02f0a917bad30994c12c24695253dcc008
get_ref core/src/InpaintSurface.cpp "$dir/InpaintSurface.cpp" 098cc3f740eb9da327713fb226d2ed8e5c61ebf0100f875e3db165b587b7e376
prefix=${VC_PREFIX:-/usr}
libdir="$prefix/lib/$(gcc -print-multiarch)"
g++ -shared -fPIC -O3 -DNDEBUG -std=c++17 -I"$dir" -I"$prefix/include" \
  -I"$prefix/include/eigen3" -I"$prefix/include/opencv4" \
  "$dir/InpaintSurface.cpp" adapter.cpp -o "$dir/vc.so" -L"$libdir" \
  -Wl,-rpath-link,"$libdir" -Wl,-z,defs -lceres -lglog -lgflags -lopencv_imgproc -lopencv_core
