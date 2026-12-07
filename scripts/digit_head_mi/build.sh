#!/bin/bash
cd /home/rrenaud/rlcr-exact/scratch_dh
{ cat page_head.html page_body.html; echo "<script>const DATA = $(cat bundle.json);"; cat page_charts.js page_render.js; echo "</script>"; } > digit_head_circuit.html
wc -c digit_head_circuit.html
