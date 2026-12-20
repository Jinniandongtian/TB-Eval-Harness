# Fix Corrupted Service Config

The file `/app/config.json` contains malformed JSON (a trailing comma and wrong port type).

Your task:
1. Fix `/app/config.json` so it is valid JSON.
2. Ensure `"port"` is an integer `8080` (not a string).
3. Ensure `"debug"` is boolean `false` and `"service"` remains `"billing-api"`.
