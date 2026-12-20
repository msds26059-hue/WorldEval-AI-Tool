# Three-minute live demonstration sequence

Use the separate final narration script and storyboard in the project package. The following is the actual UI click sequence; do not substitute a static screenshot for the requested software walkthrough.

1. Start `python app.py`, then open `http://127.0.0.1:8000` in a browser. Explain that training data are synthetic and the app uses observed 2D trajectories, not raw video.
2. In **02 / Model**, leave **Logistic regression** selected. Click **Train selected model**. Expand **Held-out classifier results and calibration** to show the 600-episode test and confusion matrix.
3. In **01 / Data**, click **Sample CSV** to download the 360-episode example. Choose that file using **Upload your evaluation CSV**, then click **Validate & evaluate**. This demonstrates a real file upload. **Load synthetic demo** loads the same built-in example directly.
4. Show **Evaluation workspace** and explain hard action match, action score and retained coverage. Validation selected w=0; this is a negative result for adding geometry, not a bug to hide.
5. Compare **Fast** with **Careful**. Fast follows the requested direction often but overshoots goals; Careful has much higher independent task success. The action score is not a success probability.
6. Choose **Careful** under **Policy**, select an episode, and point to observed/reference paths and the error curve. Explain that each path is aligned to its own start, so absolute start errors are removed.
7. Check **Show mismatches / low confidence**. Expand the episode table. Low confidence is a flag; all episodes remain included in policy means.
8. Click **Export CSV** and **Export JSON** and open an exported file to show that results can be reused. Export includes all evaluated episodes, even while a visual filter is active.
9. End with the limitations: no video tracking, no real world-model evaluation, no demonstrated real-policy validity. The repository contains executed experiments, split hashes and test logs.

The final two videos require separate recordings and genuine ElevenLabs narration as requested in the master prompt. This repository does not contain a completed MP4 or claim that a narration service was used.
