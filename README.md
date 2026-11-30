# 🦆 duckapi - duck.ai as an api

unofficial openai and anthropic compatible api for [duck.ai](https://duck.ai). it drives a real chrome through playwright, types your prompt and sends the answer back as a normal `/v1` endpoint.

we keep fixing bugs and adding new stuff, see "what's new" below.

!! this is not made by duck.ai or duckduckgo and it automates a consumer site, which their terms may not allow. duck.ai bans by ip and the ban is permanent (`418 ERR_BN_LIMIT`, no cooldown) !!

## what it does

- openai api: `/v1/chat/completions`, `/v1/models`, streaming and not
- anthropic api: `/v1/messages` and `/v1/responses`, claude code works with it
- makes images through `/v1/images/generations`
- accepts images and pdf in the api (data url, base64)
- web search with one flag: `"web_search": true`
- reasoning effort, and the dashboard shows the model's thinking
- dashboard on `/`: chat, image mode, status, logs, models
- keeps the chat alive between requests and types only the new part
- proxy pool, switches to the next proxy when one gets banned

## what's new

- thinking is visible in the dashboard chat (only where duck.ai sends it as text, gpt without search sends it encrypted)
- files and web search work through the api, not only in the dashboard
- status, usage and logs refresh every second
- log limit picker: 50 / 100 / 200 / 300 / 500
- polling requests no longer fill the logs
- logs say if the thinking setting reached duck.ai (`rewrite applied`) and when an answer came back empty
- status page shows if body rewrite got disabled (then effort and search are silently ignored)

## run

you need python 3.10+ and chrome installed

```
python run.py
```

first run makes a venv, installs everything and creates `.env`. then the dashboard opens at `http://localhost:8080/`.

| flag | what it does |
|---|---|
| `--port 9000` | other port |
| `--no-browser` | don't open the dashboard |
| `--reload` | autoreload for development |
| `--check` | check setup and port, don't start |

## use

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="your-key")
r = client.chat.completions.create(
    model="gpt-6-luna",
    messages=[{"role": "user", "content": "what is an ip address"}],
    reasoning_effort="low",
    extra_body={"web_search": True},
)
print(r.choices[0].message.content)
```

picture in a message:

```json
{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
```

## settings

everything is in `.env`, `example.env` explains each line

| name | default | what it does |
|---|---|---|
| `DUCKAI_API_KEY` | empty | bearer token. empty = open access for everyone on your network |
| `DUCKAI_MODEL` | `gpt-6-luna` | model if the client sent none |
| `DUCKAI_PROXIES` | empty | proxy list, comma separated |
| `DUCKAI_NEW_CHAT` | `0` | `1` = new chat for every request |
| `DUCKAI_PREWARM` | `1` | open the browser when the server starts |
| `PORT` | `8080` | server port |

set `DUCKAI_API_KEY` before using it anywhere except your own pc. the server listens on `0.0.0.0`

## api

| method | path | what |
|---|---|---|
| POST | `/v1/chat/completions` | chat |
| POST | `/v1/messages` | anthropic chat |
| POST | `/v1/responses` | openai responses |
| POST | `/v1/images/generations` | images, up to 4 per request |
| GET | `/v1/models` | model list from duck.ai |
| GET | `/api/status` | uptime, sessions, bans |
| GET | `/api/logs?limit=300` | last logs, up to 500 |
| GET | `/api/usage` | tokens per day, 14 days |
| GET | `/health` | alive check |

docs of the api are on `/docs` while the server runs

## if something breaks

- `418 ERR_BN_LIMIT` right away: your ip is banned, only a clean proxy helps
- chrome doesn't start: set `DUCKAI_CHROME_PATH`
- port is busy: `python run.py --port 8081`
- empty answer: open logs in the dashboard, a ban looks like an empty answer, not an error
- effort or search does nothing: check `Body rewrite` on the status tab
- no thinking block: the model sends it encrypted, try gemma or turn on web search

## license

see [LICENSE](LICENSE). it covers the code only, not your use of duck.ai
