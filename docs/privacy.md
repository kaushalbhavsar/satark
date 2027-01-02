# Private analysis

SATARK does not need to know who anyone is. Replace names with tokens where logs are
collected, and the analyzer gives the same scores.

| Step | Knows real names? |
| --- | --- |
| 1. A gateway replaces names with tokens | Yes |
| 2. SATARK analyzes the tokenized events | No |
| 3. Security sees tokens and threat scores | No |
| 4. The gateway reveals a name when its score is high enough | Yes |

## What to tokenize

| Tokenize | Keep readable |
| --- | --- |
| User names | Time |
| Computer names | Event type |
| File names and paths | Counts |
| USB disk serial numbers | Sign-in type and result |
| | Drive letter |

- **The same name must always get the same token.** Otherwise SATARK cannot learn habits or
  notice a USB disk that two people share.
- **Label files before hiding their names.** SATARK recognizes confidential files by words in
  the path. The tokenizer below keeps that label and hides the rest. It also keeps the names
  of programs that your policy blocks.

## Use it

```python
from satark.privacy import EventTokenizer, keyed_tokens

tokenize = EventTokenizer(keyed_tokens(secret_key))
private_events = [tokenize(event) for event in events]
```

Pass your [risk policy](plugins/insider.md) as the second argument if you have one, and give
the analyzer `tokenize.policy`, in which registered disks are tokens too.

`keyed_tokens` is for tests and demos, and its tokens cannot be turned back into names. In
production, use a tokenization service. Any function that takes a kind (`user`, `computer`,
`file`, or `disk`) and a value, and returns a token, will work:

```python
tokenize = EventTokenizer(lambda kind, value: my_service.protect(value, kind))
```

Products such as [Protegrity](https://docs.protegrity.com/protectors/10.0/docs/pmr/pmr_ch_protegrity_tokenization/)
offer this kind of tokenization. SATARK has not been tested with any of them.

## What tokens do not hide

Times and activity stay readable. Someone who knows a colleague's hours could still work out
which token is theirs, so limit who can see activity, not only names. Whoever runs the gateway
can see every name, so keep it apart from the security team and log every reveal.
