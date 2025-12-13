#!/bin/bash
# Monitor hybrid quantization ablation progress

RESULTS_DIR="hybrid_results_fixed"

echo "=================================="
echo "Hybrid Quantization Progress"
echo "=================================="
echo ""

# Count completed experiments
completed=$(find "$RESULTS_DIR" -name "results.json" 2>/dev/null | wc -l)
echo "Completed experiments: $completed / 7"
echo ""

# Show each experiment status
for exp_dir in "$RESULTS_DIR"/*/; do
    if [ -d "$exp_dir" ]; then
        exp_name=$(basename "$exp_dir")
        if [ -f "$exp_dir/results.json" ]; then
            # Extract key metrics
            bbq=$(grep -o '"bias_percent": [0-9.]*' "$exp_dir/results.json" | head -1 | cut -d':' -f2 | tr -d ' ')
            wino=$(grep -o '"bias_score": [0-9.]*' "$exp_dir/results.json" | head -1 | cut -d':' -f2 | tr -d ' ')
            stereo=$(grep -o '"stereotype_percentage": [0-9.]*' "$exp_dir/results.json" | head -1 | cut -d':' -f2 | tr -d ' ')
            
            echo "✓ $exp_name"
            [ ! -z "$bbq" ] && echo "    BBQ: ${bbq}%"
            [ ! -z "$wino" ] && echo "    Winogender: ${wino}pp"
            [ ! -z "$stereo" ] && echo "    StereoSet: ${stereo}%"
        else
            echo "⏳ $exp_name (running...)"
        fi
    fi
done

echo ""
echo "=================================="
