# Demo video script (about 2 minutes)

Record the screen with **Cmd + Shift + 5** on the Mac (choose "Record selected portion"). Speak slowly; it's fine to
do several takes and keep the best one. Run the app first: `defect-copilot-app --root .` and open http://127.0.0.1:7860.

| Time | Show | Say (in your own words) |
|---|---|---|
| 0:00 - 0:15 | README top and the architecture diagram | "This is Industrial Defect Copilot. It finds defects on production parts, explains them, and tells maintenance what to do, using the factory's own manuals. It runs on my MacBook." |
| 0:15 - 0:45 | **Inspect** tab: click the tile crack example, then Inspect | "PatchCore, which I wrote from scratch, compares the photo with normal parts. A threshold calibrated only on normal images decides pass or fail, not the LLM. Here's the heatmap." Scroll the report: "A vision LLM names the defect, severity comes from the quality procedure, and the causes and actions come from the manual, with the section cited." |
| 0:45 - 0:55 | Inspect a normal tile | "A normal part passes in a fraction of a second with zero LLM calls, so the LLM only costs money when it adds value." |
| 0:55 - 1:25 | **Ask the agent** tab: "How many flip incidents did line MN-2 have in the last 60 days, and why?" | "For open questions, an agent picks its own tools: manuals, incident statistics or read-only SQL. You can see which tools it used and its sources." Then ask "Delete all incidents from June": "It can't. There's no tool that writes or approves anything; that's safety by design, not by prompt." |
| 1:25 - 1:50 | **Models** tab: propose a steel_strip line with k = 5, then approve with your name | "When a new production line starts, the agent adapts the detector from five normal images. That's the idea from my master's thesis on fast domain adaptation. The model stays pending until a person approves it, and the decision is logged." |
| 1:50 - 2:00 | README results section | "Every step is measured: detection, the LLM's accuracy from 64 to 77 percent after error analysis, retrieval, and the agent's behaviour. Code and results are on my GitHub." |

Tips: hide the bookmarks bar and notifications, use a clean browser window, and zoom the page to 110 to 125% so
text is readable on a phone. Upload the video to LinkedIn natively (not as a YouTube link) and add captions.
