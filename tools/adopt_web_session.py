#!/usr/bin/env python3
"""Adopt a browser-created Colab runtime into the CLI session store.

Workaround for google-colab-cli issues #282/#273: `colab new --gpu L4`
returns HTTP 503 while the Colab web UI can allocate an L4 on the same
account. `client.list_assignments()` already returns every server-side
assignment (endpoint + runtimeProxyInfo token/url/expiry); writing that
into ~/.config/colab-cli/sessions.json lets `colab exec -s <name>` etc.
drive the browser-created runtime without a new allocation request.

Usage:
    python tools/adopt_web_session.py --list
    python tools/adopt_web_session.py --name bitnet --accelerator L4
"""
import argparse
import sys
from datetime import datetime

from colab_cli.common import State
from colab_cli.state import SessionState


def list_assignments():
    st = State()
    return st, st.client.list_assignments()


def adopt(name, accelerator):
    st, assignments = list_assignments()
    match = [a for a in assignments
             if str(getattr(a.accelerator, "value", a.accelerator)) ==
             str(accelerator).upper()]
    if not match:
        return None, assignments
    a = match[0]
    info = a.runtime_proxy_info
    expires = info.expires_at()
    s = SessionState(
        name=name,
        token=info.token,
        url=info.url,
        endpoint=a.endpoint,
        token_expires_at=expires,
        variant=str(getattr(a.variant, "name", a.variant)),
        accelerator=str(getattr(a.accelerator, "value", a.accelerator)),
        machine_shape=str(getattr(a.machine_shape, "name", a.machine_shape)),
    )
    st.store.add(s)
    return s, assignments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--name", default="bitnet")
    ap.add_argument("--accelerator", default="L4")
    a = ap.parse_args()
    st, assignments = list_assignments()
    print(f"assignments: {len(assignments)}")
    for x in assignments:
        print(" -", getattr(x.accelerator, "value", x.accelerator),
              x.endpoint, "variant", getattr(x.variant, "name", x.variant),
              "shape", getattr(x.machine_shape, "name", x.machine_shape))
    if a.list:
        return 0
    s, assignments = adopt(a.name, a.accelerator)
    if s is None:
        print(f"no {a.accelerator} assignment found to adopt")
        return 2
    print("adopted", s.name, "endpoint", s.endpoint,
          "expires", s.token_expires_at.isoformat() if s.token_expires_at else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
