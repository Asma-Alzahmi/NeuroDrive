# NeuroDrive — AI Racing Lab

A dependency-free browser experiment in deep reinforcement learning for autonomous racing. Open `index.html` in a modern browser or deploy the repository root with GitHub Pages.

## Test the pretrained AI

1. Open `index.html` in your browser.
2. Click **Choose File** next to **Import weights**.
3. Select [neurodrive-weights.json](./neurodrive-weights.json) from the project folder.

The AI starts driving immediately in evaluation mode with exploration and learning turned off. No additional training is required.

## Demo

[Watch the NeuroDrive simulator in action (MP4, 9.2 MB)](./demo.mp4)

If GitHub shows a file preview without a video player, choose **View raw** to open or download the recording.

## Features
- Three procedural winding circuits; changing circuits resets training.
- Seven ray-cast sensors and three discrete steering actions.
- Dense DQN (7 → 24 → 16 → 3), ReLU, linear outputs, clipped TD gradients, replay buffer (12,000), periodically synchronized target network.
- Epsilon-greedy exploration, progress rewards, collision penalties, live episode returns, evaluation mode and JSON weight export/import.

## Run
Open index.html. Increase steps per frame to accelerate training. Test agent disables exploration and updates. Export weights to preserve a policy. Import starts evaluation with those weights; optimizer/replay state is not preserved.

## Deploy
Create a public GitHub repository, upload the contents of this directory to its root, then choose Settings → Pages → Deploy from a branch → main → /(root). Add the resulting URL to your repository description.

## Limitations
Educational implementation using plain JavaScript, fixed speed and point collision detection. Training is stochastic; convergence and transfer to new tracks are not guaranteed. The graph shows training returns, not independent evaluation. No benchmark results are included. The model uses sequential replay-sample SGD rather than a vectorized optimizer. Best lap and lap count include evaluation runs.

## Files
- index.html: interface
- style.css: responsive styling
- neural-network.js: DQN and gradient updates
- simulation.js: environment, training loop and visualization
- neurodrive-weights.json: pretrained model weights for evaluation
