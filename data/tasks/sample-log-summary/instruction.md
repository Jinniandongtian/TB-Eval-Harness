# Summarize Application Error Logs

Inspect `/app/app.log` and write a JSON summary to `/app/summary.json` with exact keys:
- `"total_lines"`: integer total number of non-empty lines
- `"error_count"`: integer number of lines containing `ERROR`
- `"warn_count"`: integer number of lines containing `WARN`
