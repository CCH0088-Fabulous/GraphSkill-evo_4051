# 将 python -m repro 的参数交给统一命令行入口，并把执行结果返回为进程退出码。
from repro.cli import main

raise SystemExit(main())
