"""B3 分发 CI 门禁：实跑打包脚本并验证既有产物契约。"""

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SKILLS_ZIP_FILES = (
    "skills/govio-eda/SKILL.md",
    "skills/govio-eda/references/business-inputs.md",
    "skills/govio-eda/references/phase-1-profile.md",
    "skills/govio-eda/references/phase-2-relations.md",
    "skills/govio-eda/references/phase-3-verify.md",
    "skills/govio-eda/references/phase-4-consistency.md",
    "skills/govio-meta/SKILL.md",
    "skills/govio-observe/SKILL.md",
    "skills/govio-observe/assets/visualize-relations-schema.json",
    "skills/govio-query/SKILL.md",
    "skills/govio-query/reference-falkordb.md",
    "skills/govio-query/reference-ladybug.md",
    "skills/govio-reconcile/SKILL.md",
    "skills/govio-reconcile/references/phase-1-define.md",
    "skills/govio-reconcile/references/phase-2-load.md",
    "skills/govio-reconcile/references/phase-3-aggregate.md",
    "skills/govio-reconcile/references/phase-4-compare.md",
    "skills/govio-reconcile/references/phase-5-enrich.md",
    "skills/govio/SKILL.md",
    "skills/govio/data/eval-prompts.json",
    "skills/govio/eval.md",
)
PACKAGING_INPUTS = (
    "pyproject.toml",
    "package_skills.py",
    "scripts",
    "packaging",
    "skills",
)


def _tracked_distribution_checkout(target: Path) -> Path:
    """复制 Git 已跟踪的分发输入，排除本地生成物和忽略文件

    Args:
        target: 临时检出目录

    Returns:
        Path: 干净分发检出目录
    """
    git = shutil.which("git")
    assert git is not None, "分发干净检出验收需要 Git"
    result = subprocess.run(
        [git, "ls-files", "-z", "--", *PACKAGING_INPUTS],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    names = result.stdout.split("\0")
    assert names[-1] == ""
    for name in names[:-1]:
        source = REPO_ROOT / name
        assert source.is_file(), f"分发输入未入仓或缺失: {name}"
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
    return target


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """构造不含生成物的分发输入检出

    Args:
        tmp_path: pytest 临时目录

    Returns:
        Path: 临时检出目录
    """
    return _tracked_distribution_checkout(tmp_path / "checkout")


def _run_packager(repo: Path, script: str, *args: str) -> None:
    """在临时检出中通过独立进程运行真实打包脚本

    子进程的标准流显式使用 UTF-8；仅指定读取管道的编码，不能改变 Windows
    Python 按 cp1252 编码 stdout 的默认行为。

    Args:
        repo: 临时检出目录
        script: 仓库相对脚本路径
        *args: 脚本参数
    """
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [sys.executable, str(repo / script), *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _files(root: Path) -> dict[str, bytes]:
    """读取目录内全部文件的相对路径与内容

    Args:
        root: 待读取目录

    Returns:
        dict[str, bytes]: POSIX 相对路径到文件内容的映射
    """
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _assert_skills_zip(repo: Path, archive: Path) -> None:
    """校验 skills zip 的 21 条目、确切名称与内容

    Args:
        repo: 临时检出目录
        archive: skills zip 路径
    """
    with ZipFile(archive) as zipped:
        names = zipped.namelist()
        assert len(names) == 21
        assert set(names) == set(EXPECTED_SKILLS_ZIP_FILES)
        expected = {
            name: (repo / name).read_bytes() for name in EXPECTED_SKILLS_ZIP_FILES
        }
        assert {name: zipped.read(name) for name in names} == expected


def _assert_skills_directory(repo: Path, skills_dir: Path) -> None:
    """校验分发目录中的 skills 副本与源文件逐字节一致

    Args:
        repo: 临时检出目录
        skills_dir: 产物 skills 根
    """
    expected = {
        name.removeprefix("skills/"): (repo / name).read_bytes()
        for name in EXPECTED_SKILLS_ZIP_FILES
    }
    assert _files(skills_dir) == expected


def _assert_shell_artifact(source: Path, artifact: Path, version: str) -> None:
    """校验壳包仅改写 package.json.version，其余文件与源逐字节一致

    Args:
        source: 壳包源目录
        artifact: 壳包产物目录
        version: 期望注入版本
    """
    source_files = _files(source)
    artifact_files = _files(artifact)
    assert artifact_files.keys() == source_files.keys()
    for name, content in source_files.items():
        if name != "package.json":
            assert artifact_files[name] == content, name
    expected_manifest = json.loads(source_files["package.json"])
    expected_manifest["version"] = version
    assert json.loads(artifact_files["package.json"]) == expected_manifest


def test_clean_checkout_builds_all_distribution_artifacts(checkout: Path) -> None:
    """三支脚本实跑：结构、内容、默认版本与重复构建均符合既有契约"""
    version = tomllib.loads((checkout / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    output = checkout / "dist"
    _run_packager(checkout, "package_skills.py")
    _run_packager(checkout, "scripts/package_pi_extension.py", "--output", str(output))
    _run_packager(
        checkout,
        "scripts/package_harness_plugin.py",
        "--output",
        str(output),
        "--skills-bundle",
    )

    _assert_skills_zip(checkout, output / "govio-skills.zip")
    pi_dir = output / f"govio-pi-{version}"
    dsh_dir = output / f"govio-dsh-{version}"
    _assert_shell_artifact(checkout / "packaging" / "pi", pi_dir, version)
    _assert_shell_artifact(checkout / "packaging" / "deepseek", dsh_dir, version)

    pi_manifest = json.loads((pi_dir / "package.json").read_text(encoding="utf-8"))
    assert pi_manifest["pi"] == {
        "extensions": ["extensions/govio-tools.ts"],
        "skills": ["skills", "!skills/govio/assets/**"],
    }
    _assert_skills_directory(checkout, pi_dir / "skills")
    assert (dsh_dir / "lib" / "index.js").read_bytes()
    assert (dsh_dir / "lib" / "types" / "index.d.ts").read_bytes()
    dsh_manifest = json.loads((dsh_dir / "package.json").read_text(encoding="utf-8"))
    assert dsh_manifest["dsh"] == {"bundle": {"patch": "./cordis.patch.yml"}}
    _assert_skills_directory(checkout, output / "govio-dsh-skills")

    first_files = {
        "pi": _files(pi_dir),
        "dsh": _files(dsh_dir),
        "dsh-skills": _files(output / "govio-dsh-skills"),
    }
    _run_packager(checkout, "package_skills.py")
    _run_packager(checkout, "scripts/package_pi_extension.py", "--output", str(output))
    _run_packager(
        checkout,
        "scripts/package_harness_plugin.py",
        "--output",
        str(output),
        "--skills-bundle",
    )
    assert _files(pi_dir) == first_files["pi"]
    assert _files(dsh_dir) == first_files["dsh"]
    assert _files(output / "govio-dsh-skills") == first_files["dsh-skills"]
    _assert_skills_zip(checkout, output / "govio-skills.zip")


@pytest.mark.parametrize(
    ("script", "source_name", "artifact_name"),
    [
        pytest.param(
            "scripts/package_pi_extension.py", "pi", "govio-pi-1.2.3", id="pi"
        ),
        pytest.param(
            "scripts/package_harness_plugin.py",
            "deepseek",
            "govio-dsh-1.2.3",
            id="deepseek",
        ),
    ],
)
def test_shell_packagers_inject_requested_version(
    checkout: Path, script: str, source_name: str, artifact_name: str
) -> None:
    """实际运行 --version：产物目录与 manifest 同步注入，源 manifest 不被改写"""
    source = checkout / "packaging" / source_name
    before = (source / "package.json").read_bytes()
    output = checkout / "dist"
    _run_packager(checkout, script, "--version", "1.2.3", "--output", str(output))

    _assert_shell_artifact(source, output / artifact_name, "1.2.3")
    assert (source / "package.json").read_bytes() == before


def test_skills_zip_contract_detects_missing_observe_resource(checkout: Path) -> None:
    """反向门禁：自带 assets 丢失时，21 条目契约必须拒绝不完整的 zip"""
    resource = (
        checkout
        / "skills"
        / "govio-observe"
        / "assets"
        / "visualize-relations-schema.json"
    )
    resource.unlink()
    _run_packager(checkout, "package_skills.py")

    with pytest.raises(AssertionError):
        _assert_skills_zip(checkout, checkout / "dist" / "govio-skills.zip")


def test_cp1252_stdout_keeps_real_packaging_tests_working(checkout: Path) -> None:
    """cp1252 stdout 先复现原错误，再证明两个真实打包测试仍通过。"""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "cp1252"
    env["PYTHONUTF8"] = "0"

    source = (checkout / "package_skills.py").read_text(encoding="utf-8")
    assert 'print(f"✓ {OUTPUT}（{len(files)} 个文件）")' in source
    reproduced = subprocess.run(
        [sys.executable, str(checkout / "package_skills.py")],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert reproduced.returncode != 0
    assert "UnicodeEncodeError" in reproduced.stderr
    assert "cp1252" in reproduced.stderr
    assert "\\u2713" in reproduced.stderr

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_distribution_ci.py::test_clean_checkout_builds_all_distribution_artifacts",
            "tests/test_distribution_ci.py::test_skills_zip_contract_detects_missing_observe_resource",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
