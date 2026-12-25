# Record: vhs realeval.tape   (needs ollama with qwen3.5:4b)
Output realeval.mp4
Output realeval.gif

Require uv
Set Shell zsh
Set FontSize 15
Set Width 1300
Set Height 820
Set Padding 20
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms

Hide
Type "setopt interactivecomments; rm -rf runs; export PS1='$ '; clear"
Enter
Show

Type "# realeval: is this model safe to leave alone?"
Enter
Sleep 1s
Type "cat tasks.jsonl | head -2"
Enter
Sleep 3s

Type "# one command: your tasks, plus traps made from them"
Enter
Type "uv run realeval test tasks.jsonl qwen3.5:4b"
Enter
Sleep 5s
# the model run takes ~2 min: skip the wait in the recording
Hide
Wait+Screen@400s /Every detail/
Show
Sleep 10s
