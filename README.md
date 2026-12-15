# solarian-base

The `solarian base` command: link a Solarian project to [Solarian Base](https://solarian.dev), deploy it, train on cloud GPUs, serve endpoints, and track experiments.

```bash
pip install -e plugins/solarian-base
solarian base login
solarian base link --project arm1 --create
solarian base train <name>
```

`solarian base --help` lists every action.

## License

[Apache License 2.0](LICENSE). Copyright 2026 PrimaryKey Inc. See [NOTICE](NOTICE). This license covers the client only; the Solarian Base service is offered under its own terms.

Solarian, Solarian Base and the Solarian logo are trademarks of PrimaryKey Inc. See the [trademark policy](https://github.com/solarian-dev/solarian/blob/main/TRADEMARKS.md).
