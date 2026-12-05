# pairwise-scroll-parallax

## 领域

应用开发

## 主题

滚动视差与吸顶

## 说明

位移按容器边界、锚点按偏移补偿、动画按性能降级。

## 目录

- `web/__init__.py`
- `web/parallax.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_parallax.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
