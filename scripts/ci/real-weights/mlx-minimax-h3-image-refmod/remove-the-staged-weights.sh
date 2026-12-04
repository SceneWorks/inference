# SW-7368: delete the copy stage-the-probe-weights-locally.sh made, if it made one. The cache itself is
# never under this directory.
weights="$RUNNER_TEMP/minimax-h3-image-refmod-weights-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
rm -rf -- "$weights"
