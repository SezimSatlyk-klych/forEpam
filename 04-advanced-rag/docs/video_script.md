# Demo video script (about 2.5 minutes)

Before recording: `docker compose up -d`, Ollama running, `source .venv/bin/activate`, `streamlit run app.py` open in the browser. Run every command once
so that the models are loaded.

| # | Time | Show | Say |
|---|---|---|---|
| 1 | 0:00-0:20 | `REPORT.md` §1-2 | "This is ChessMentor, my chess coach RAG from Module 3. For Module 4 I measured and improved its retrieval. The main metric is Evidence Recall at 5: is the fact needed for the answer really in the five chunks the LLM receives? If it is not there, the LLM can only refuse or invent." |
| 2 | 0:20-0:40 | `eval/questions.json`, then §4 of the report | "I wrote 123 labelled questions before measuring and split them into dev and test. The average baseline was 0.63, but by type I saw the real problem: ECO codes and follow-up questions almost always failed." |
| 3 | 0:40-1:05 | `python -m chessrag.cli search "What are the plans for both sides in E97?" --baseline`, then without `--baseline` | "Before: E97 is a meaningless string for an embedding, so the results are wrong. After: the code is looked up in the metadata, and the King's Indian is first." |
| 4 | 1:05-1:25 | `python -m chessrag.cli search "Does it have any drawbacks?" --after "What is the Dutch Defence?" --baseline`, then without `--baseline` | "A follow-up question. Before, the search did not know what 'it' is. Now the previous question is added, and the Dutch Defence is first." |
| 5 | 1:25-1:50 | Streamlit: "What is the Dutch Defence?", then "Does it have any drawbacks?", open Sources | "The same in the chat, with sources. The toggle on the left switches the old and the new retrieval." |
| 6 | 1:50-2:10 | `python eval/run_eval.py --check` | "The measurements are automated. The full run compares all iterations and rewrites the tables in the report." |
| 7 | 2:10-2:40 | `REPORT.md` §5-7 | "Keyword search alone gave only 9 percent on test. Notation lookup, chat history and a reranker brought it to 0.965, plus 53 percent, while normal fluctuation is about 0.02. An LLM rewrite was slower and no better than a simple rule, so I rejected it. Limitations are in section 8. Thank you!" |

Upload the video with "Anyone with the link" access, then put the link into `README.md` and the submission .txt file.
