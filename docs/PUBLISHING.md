# 本地验证与首次发布

本仓库的交付目标是：在本地能够完整验证；配置好 GitHub 身份和远端后能够直接推送。维护者应亲自确认仓库名、可见性、许可证和作者署名，再执行公开发布。

## 1. 本地状态

```bash
git status
git log -1 --format='%h %an <%ae> %s'
python scripts/check_repository.py
python -m unittest discover -s tests -v
```

本项目文件位于工作区的 `finmath-to-ai/` 目录。初版由编辑助手整理并提交；若提交使用的是本地临时身份，请先改为你自己的 Git 署名，再推送：

```bash
git config user.name "你的名字"
git config user.email "你的 GitHub noreply 或已验证邮箱"
git commit --amend --reset-author --no-edit
```

用真实身份重写初版提交会改变提交哈希，这是正常现象。不要把 token 写进 `.git/config`、远程 URL 或仓库文件。

## 2. 创建远端

在 GitHub 上创建空仓库，并选择是否公开。若希望保留协议识别与贡献者网络，建议使用公开仓库。网页端创建后，用你习惯的认证方式连接：

```bash
git remote add origin <你的仓库 URL>
git push -u origin main
```

也可以用安装了 GitHub CLI 的机器创建：

```bash
gh auth login
gh repo create <账户或组织>/finmath-to-ai --public --source=. --remote=origin --push
```

本项目交付时未配置 GitHub 登录，也没有创建远端仓库；上面的命令不会自动执行。推送到公开仓库前，请检查没有未公开数据、个人信息、密钥或第三人受限材料被一并提交。

## 3. 推送后检查

- GitHub Actions 的 `ci` 工作流为绿色；仓库首页能读到 README；
- 仓库 About 简短描述、Topics（例如 `financial-mathematics`、`machine-learning`、`open-education`）已设置；
- LICENSE 文件可见，并在 README 的许可段落说明正文与代码的双许可；
- 若存在私人审阅分支，不在公开仓库保留未核验的原始转录；
- 发布工具自动生成的版本标签不与本文混淆。版本号应基于实际内容与验证记录。
