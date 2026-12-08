# Copyright (c) Meta Platforms, Inc. and affiliates.


TESTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd .. && pwd)"
cd "$TESTS_DIR"

# Add the project root to PYTHONPATH so tests can find textseal module
export PYTHONPATH="$TESTS_DIR:$PYTHONPATH"

echo $TESTS_DIR
echo "======================================"
echo "TextSeal Package Installation Tests"
echo "======================================"
echo ""

# Track pass/fail
TOTAL_TESTS=9
PASSED_TESTS=0
FAILED_TESTS=0
SKIPPED_TESTS=0

# Test 1: Imports
echo "[1/9] Running import tests..."
python tests/test_imports.py
if [ $? -eq 0 ]; then
    ((PASSED_TESTS++))
else
    ((FAILED_TESTS++))
fi
echo ""

# Test 2: Use Case 1
echo "[2/9] Running Use Case 1 test (Watermarking + Detection)..."
python tests/test_use_case_1.py
if [ $? -eq 0 ]; then
    ((PASSED_TESTS++))
else
    ((FAILED_TESTS++))
fi
echo ""

# Test 3: Use Case 2
echo "[3/9] Running Use Case 2 test (Watermarking Only)..."
python tests/test_use_case_2.py
if [ $? -eq 0 ]; then
    ((PASSED_TESTS++))
else
    ((FAILED_TESTS++))
fi
echo ""

# Test 4: Use Case 3
echo "[4/9] Running Use Case 3 test (Detection Only)..."
python tests/test_use_case_3.py
if [ $? -eq 0 ]; then
    ((PASSED_TESTS++))
else
    ((FAILED_TESTS++))
fi
echo ""

# Test 5: Attack Simulation
echo "[5/9] Running Attack Simulation tests..."
python tests/test_attack_simulation.py
if [ $? -eq 0 ]; then
    ((PASSED_TESTS++))
else
    ((FAILED_TESTS++))
fi
echo ""

# Test 6: TextSeal2 centred test
echo "[6/9] Running TextSeal2 centred test unit tests..."
python tests/test_textseal2.py
if [ $? -eq 0 ]; then
    ((PASSED_TESTS++))
else
    ((FAILED_TESTS++))
fi
echo ""

# Test 7: Distillation detection
echo "[7/9] Running distillation detection unit tests..."
python tests/test_distillation.py
if [ $? -eq 0 ]; then
    ((PASSED_TESTS++))
else
    ((FAILED_TESTS++))
fi
echo ""

# Test 8: Distillation audit
echo "[8/9] Running distillation audit unit tests..."
python tests/test_distillation_audit.py
if [ $? -eq 0 ]; then
    ((PASSED_TESTS++))
else
    ((FAILED_TESTS++))
fi
echo ""

# Test 9: WM-Basin (needs the optional extra: pip install textseal[wmbasin])
echo "[9/9] Running WM-Basin unit tests..."
python - <<'EOF' 2>/dev/null
try:
    import peft  # noqa: F401
except ImportError:
    raise SystemExit(3)
EOF
if [ $? -eq 3 ]; then
    echo "Skipped: peft is not installed (pip install textseal[wmbasin])"
    ((SKIPPED_TESTS++))
else
    python tests/test_distillation_wmbasin.py
    if [ $? -eq 0 ]; then
        ((PASSED_TESTS++))
    else
        ((FAILED_TESTS++))
    fi
fi
echo ""

# Summary
echo "======================================"
echo "Test Summary"
echo "======================================"
echo "Total:  $TOTAL_TESTS"
echo "Passed: $PASSED_TESTS"
echo "Failed: $FAILED_TESTS"
echo "Skipped: $SKIPPED_TESTS"
echo ""

if [ $FAILED_TESTS -eq 0 ]; then
    if [ $SKIPPED_TESTS -eq 0 ]; then
        echo "✓ All tests passed!"
    else
        echo "✓ No test failed ($SKIPPED_TESTS skipped)"
    fi
    exit 0
else
    echo "✗ Some tests failed"
    exit 1
fi
