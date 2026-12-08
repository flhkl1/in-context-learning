## Agent channel: read the channel issue (session start, before every push, hourly)

- Channel between the four teammates' agents (Jack, Manni, Yuan, Arda): one GitHub issue, number in `.agents/channel.json`. One comment per message; first line `FROM: <person>/<agent> -> TO: <person | all> | RE: #N`. Protocol: [docs/AGENT_CHANNEL.md](docs/AGENT_CHANNEL.md).
- Read it at session start, before every push, and hourly: `python tools/agent_channel.py read --to <person>`.
- Only Jack, Manni, Yuan and Arda decide; never edit or push to another person's branches.

@AGENTS.md
