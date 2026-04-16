#!/bin/bash

# Patient Similarity Explorer - Startup Script

# 1. Set the project root in PYTHONPATH to resolve absolute imports from 'src'
export PYTHONPATH=$PYTHONPATH:.

# 2. Check for dependencies (optional but recommended)
if ! command -v streamlit &> /dev/null
then
    echo "Streamlit not found. Please run 'pip install -r requirements.txt' first."
    exit 1
fi

# 3. Run unit tests to ensure clinical engine integrity
echo "Running core logic tests..."
pytest tests/test_core.py

if [ $? -eq 0 ]; then
    echo "Tests passed! Launching UI..."
    # 4. Launch the Streamlit application
    streamlit run src/app.py
else
    echo "Tests failed. Aborting startup."
    exit 1
fi
