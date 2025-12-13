#!/bin/bash

# Monitor comprehensive ablation study progress

LOG_FILE="comprehensive_gpt2.log"
RESULTS_DIR="comprehensive_results_gpt2"

echo "===================================="
echo "Ablation Study Progress Monitor"
echo "===================================="
echo ""

# Check if process is running
PID=$(pgrep -f "comprehensive_ablation.py")
if [ -n "$PID" ]; then
    echo "✓ Process running (PID: $PID)"
else
    echo "✗ Process not running"
fi

echo ""
echo "Log file tail (last 15 lines):"
echo "------------------------------------"
tail -15 $LOG_FILE

echo ""
echo "Experiments completed:"
echo "------------------------------------"
if [ -d "$RESULTS_DIR" ]; then
    ls -1 $RESULTS_DIR/*.json 2>/dev/null | wc -l
    echo ""
    echo "Files:"
    ls -lh $RESULTS_DIR/*.json 2>/dev/null | tail -5
else
    echo "Results directory not yet created"
fi

echo ""
echo "To follow live progress: tail -f $LOG_FILE"
echo "To check this again: bash monitor_progress.sh"
