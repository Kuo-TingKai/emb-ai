#!/usr/bin/env bash
# Configure and build C++ project; run tests if GTest is available.
set -e
cd "$(dirname "$0")/../cpp"
mkdir -p build
cd build
cmake .. -DBUILD_TESTS=ON
cmake --build .
if [ -f ./emb_ai_tests ]; then
    ./emb_ai_tests
fi
echo "Run main demo: ./emb_ai_main"
