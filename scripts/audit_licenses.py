"""Report installed direct and transitive dependency licence metadata."""

from __future__ import annotations
import re
import sys
from collections import deque
from importlib import metadata

ROOTS = ("torch", "PyYAML", "pytest", "pytest-cov", "mypy", "onnxruntime")
COPYLEFT_PATTERN = re.compile(r"\b(?:A?GPL|GNU GENERAL PUBLIC LICENSE)\b", re.IGNORECASE)

def normalise_name(name: str) -> str:
	"""Return the canonical comparison form used by package metadata."""
	return re.sub(r"[-_.]+", "-", name).lower()

def requirement_name(requirement: str) -> str:
	"""Extract a distribution name without importing a packaging parser."""
	return re.split(r"[\s\[<>=!~;(@]", requirement, maxsplit=1)[0]

def licence_for(distribution: metadata.Distribution) -> str:
	"""Return the most useful available licence metadata field."""
	expression = distribution.metadata.get("License-Expression")
	if expression:
		return expression.strip()
	declared = distribution.metadata.get("License")
	if declared and declared.strip().upper() != "UNKNOWN":
		return declared.strip().replace("\n", " ")
	classifiers = distribution.metadata.get_all("Classifier") or []
	licences = [value.partition("License ::")[-1].strip() for value in classifiers if "License ::" in value]
	return "; ".join(licences) if licences else "UNKNOWN"

def walk_installed(roots: tuple[str, ...]) -> list[metadata.Distribution]:
	"""Return installed distributions reachable from the supplied root names."""
	installed = {normalise_name(dist.metadata.get("Name", "")): dist for dist in metadata.distributions()}
	queue = deque(normalise_name(root) for root in roots)
	seen = set()
	result = []
	while queue:
		name = queue.popleft()
		if name in seen:
			continue
		seen.add(name)
		distribution = installed.get(name)
		if distribution is None:
			continue
		result.append(distribution)
		for requirement in distribution.requires or []:
			dependency = normalise_name(requirement_name(requirement))
			if dependency:
				queue.append(dependency)
	return sorted(result, key=lambda item: normalise_name(item.metadata.get("Name", "")))

def main() -> int:
	"""Print a Markdown table and fail when strong-copyleft metadata is detected."""
	print("| Distribution | Version | Licence metadata | Strong-copyleft flag |")
	print("| :--- | :--- | :--- | :--- |")
	blocked = False
	for distribution in walk_installed(ROOTS):
		name = distribution.metadata.get("Name", "UNKNOWN")
		licence = licence_for(distribution)
		is_copyleft = bool(COPYLEFT_PATTERN.search(licence))
		blocked = blocked or is_copyleft
		print(f"| {name} | {distribution.version} | {licence.replace('|', '/')} | {'yes' if is_copyleft else 'no'} |")
	return 1 if blocked else 0

if __name__ == "__main__":
	raise SystemExit(main())
