"""Enqueue local edge metadata/evidence or drain its durable upload spool."""

import argparse
import json
import os
from pathlib import Path

from app.services.edge_spool import EdgeUploadSpool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spool", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    enqueue = commands.add_parser("enqueue")
    enqueue.add_argument("--event", type=Path, required=True)
    for kind in ("crop", "frame", "video"):
        enqueue.add_argument("--" + kind, type=Path)
    drain = commands.add_parser("drain")
    drain.add_argument("--server", required=True)
    drain.add_argument("--authorization-env", default="SIGHTINDEX_EDGE_AUTHORIZATION")
    commands.add_parser("status")
    retry = commands.add_parser("retry")
    retry.add_argument("key")
    args = parser.parse_args()
    spool = EdgeUploadSpool(args.spool)
    if args.command == "enqueue":
        print(
            spool.enqueue(
                json.loads(args.event.read_text()),
                {
                    kind: getattr(args, kind)
                    for kind in ("crop", "frame", "video")
                    if getattr(args, kind)
                },
            )
        )
    elif args.command == "drain":
        authorization = os.environ.get(args.authorization_env)
        if not authorization:
            parser.error("authorization environment variable is required")
        print(json.dumps(spool.drain(args.server, authorization)))
    elif args.command == "retry":
        spool.retry_blocked(args.key)
    else:
        print(json.dumps(spool.status()))


if __name__ == "__main__":
    main()
