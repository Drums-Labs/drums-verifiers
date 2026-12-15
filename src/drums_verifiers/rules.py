"""Task rules: per-task rules carried inside the OSWorld task JSON, applied the same way by the trainer (here) and by the
Drums eval worker (services/evals/src/attempts/rules.ts in the drums monorepo, which keeps these strings byte for byte).

    task["drums_rules"] = {"require_done": true | false, "terminal": "allowed" | "blocked", "scope": "any" | "strict" | "expect_only"}

Absent (or {}): today's behaviour. Both keys are optional.

require_done
    The agent gets one more tool, `computer_done` (no arguments). Calling it ends the attempt before the next model call;
    tool calls after it in the same reply do nothing. The end state is verified as always, but the reward is 1 only when
    done was called: an attempt that stops without it, or hits the turn cap, scores 0 (a valid 0, not a dropped trace).
    Models can keep acting after the task is done when only the end state is scored; an explicit done ends that.
    The system prompt's last sentence tells the model to call it (DONE_SENTENCE).

terminal: "blocked"
    The agent must solve the task without a terminal.
    Disallow: the key tool refuses the shortcuts that open a terminal or a command runner (ctrl+alt+t, super+t,
      alt+f2) as an invalid action; the hybrid style's shell tool is refused too. A setup step appended to the task's
      config (TERMINAL_SETUP_SCRIPT, run as the desktop user like any `execute` step) clears GNOME's terminal and run
      dialog shortcuts, takes terminals off the dock, hides every terminal launcher from the app grid and search, closes
      any terminal already open, and installs the detector's hook.
    Detect: after the attempt and before the verifier, TERMINAL_DETECT_SCRIPT runs in the desktop (an `execute` step,
      which is not a terminal) and reports any of
        shell      an interactive bash started on a terminal (the hook appended to ~/.bashrc logs every interactive
                   shell whose input is a tty, whatever opened it: a terminal app, a file manager's "Open in Terminal",
                   an editor's built-in terminal; an app that runs `bash -i` with no tty only to read the environment,
                   as VS Code does when it starts, is not logged)
        marker     the hook's log is gone (deleted)
        history    ~/.bash_history changed size since setup (the hook also makes bash write history at every prompt)
        process    a terminal emulator process is still running
      Any of them: the attempt scores 0 with reason "terminal used" (a valid 0). Non-interactive commands (drumsd's
      `execute` steps, the scripted solutions of the verifier check) start no interactive shell and are not detected.

scope: "strict"
    No side effects. drumsd's verify compares the files under the task's scope roots (evaluator.scope) with their state
    at the start; the reward is 1 only when that check ran and found no file changed, created or deleted outside the
    task's allow list. Anything else (a change, or a scope check that did not run) scores 0 with reason
    "scope violation" (a valid 0). "any" (the default) only reports the change in the audit, as before. The eval
    worker applies the same rule (drums services/evals/src/attempts/rules.ts, label scope_violation).
scope: "expect_only"
    "strict" over every side effect. The task's evaluator.scope must have mode "expect_only": drumsd scans the whole
    home folder (app state included) against the state recorded after setup and lists every change outside the task's
    `expected` globs. A score counts only when that check ran in that mode and found nothing; an older drumsd that does
    not know the mode is a scope check that did not run.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass

DONE_TOOL = "computer_done"
DONE_DESCRIPTION = "Call this once the task is complete: it ends the episode. Nothing you do after it is carried out."
DONE_SENTENCE = "When the task is complete, call computer_done; the task counts only if you call it."
DONE_TEXT = "Marked as done."
AFTER_DONE_TEXT = "The task was already marked as done; no action was taken."
TERMINAL_REFUSAL = "this task must be done without a terminal; {what} is not allowed"
TERMINAL_USED = "terminal used"
SCOPE_VIOLATION = "scope violation"

SETUP_MARK = "drums-terminal-rule"

TERMINAL_SETUP_SCRIPT = r"""# drums-terminal-rule: no terminal in this task
d="$HOME/.cache/drums"
mkdir -p "$d" "$HOME/.local/share/applications"
: > "$d/terminal-used"
if [ -f "$HOME/.bash_history" ]; then wc -c < "$HOME/.bash_history" > "$d/bash-history-size"; else echo 0 > "$d/bash-history-size"; fi
if ! grep -q drums-terminal-rule-tty "$HOME/.bashrc" 2>/dev/null; then
  printf '%s\n' '# drums-terminal-rule-tty' 'case $- in *i*) if [ -t 0 ] && [ -z "$VSCODE_RESOLVING_ENVIRONMENT" ]; then echo "$(date +%s) $$" >> "$HOME/.cache/drums/terminal-used"; PROMPT_COMMAND="history -a${PROMPT_COMMAND:+;$PROMPT_COMMAND}"; fi;; esac' >> "$HOME/.bashrc"
fi
for f in /usr/share/applications/*.desktop /usr/local/share/applications/*.desktop; do
  [ -f "$f" ] || continue
  if grep -qE '^Categories=.*TerminalEmulator|^Exec=[^ ]*(gnome-terminal|xterm|x-terminal-emulator|konsole|tilix|terminator|kgx)' "$f"; then
    printf '[Desktop Entry]\nType=Application\nName=Hidden\nHidden=true\nNoDisplay=true\n' > "$HOME/.local/share/applications/${f##*/}"
  fi
done
if command -v gsettings >/dev/null 2>&1; then
  gsettings set org.gnome.settings-daemon.plugins.media-keys terminal "[]" 2>/dev/null || gsettings set org.gnome.settings-daemon.plugins.media-keys terminal "" 2>/dev/null
  gsettings set org.gnome.desktop.wm.keybindings panel-run-dialog "[]" 2>/dev/null
  fav=$(gsettings get org.gnome.shell favorite-apps 2>/dev/null)
  if [ -n "$fav" ]; then
    new=$(python3 -c 'import ast,sys; v=ast.literal_eval(sys.argv[1].replace("@as ", "")); print(repr([a for a in v if "erminal" not in a and "xterm" not in a]))' "$fav" 2>/dev/null)
    [ -n "$new" ] && gsettings set org.gnome.shell favorite-apps "$new" 2>/dev/null
  fi
fi
pkill -u "$(id -u)" -x 'gnome-terminal-|gnome-terminal|xterm|uxterm|x-terminal-emul|konsole|xfce4-terminal|tilix|terminator|kgx|lxterminal|mate-terminal' 2>/dev/null
exit 0
"""

TERMINAL_DETECT_SCRIPT = r"""d="$HOME/.cache/drums"; r=""
if [ -f "$d/terminal-used" ]; then [ -s "$d/terminal-used" ] && r="$r shell"; else r="$r marker"; fi
b0=$(cat "$d/bash-history-size" 2>/dev/null || echo 0); b1=0
[ -f "$HOME/.bash_history" ] && b1=$(wc -c < "$HOME/.bash_history")
[ "$((b1 + 0))" -ne "$((b0 + 0))" ] 2>/dev/null && r="$r history"
ps -u "$(id -u)" -o comm= 2>/dev/null | grep -qxE 'gnome-terminal-|gnome-terminal|xterm|uxterm|x-terminal-emul|konsole|xfce4-terminal|tilix|terminator|kgx|lxterminal|mate-terminal|kitty|alacritty|urxvt|guake' && r="$r process"
echo "drums-terminal:${r:- none}"
exit 0
"""

DETECT_REASONS = ("shell", "marker", "history", "process")


class RulesError(ValueError):
    """The task's drums_rules is malformed (the task's fault)."""


@dataclass(frozen=True)
class Rules:
    require_done: bool = False
    terminal_blocked: bool = False
    scope_strict: bool = False
    scope_expect_only: bool = False


def parse_rules(task: dict | None) -> Rules | None:
    """The task's rules, or None when it has none (today's behaviour). Raises RulesError on a malformed value."""
    r = (task or {}).get("drums_rules")
    if r is None:
        return None
    if not isinstance(r, dict):
        raise RulesError("drums_rules must be an object")
    extra = set(r) - {"require_done", "terminal", "scope"}
    if extra:
        raise RulesError(f"drums_rules has unknown keys: {', '.join(sorted(extra))}")
    done = r.get("require_done", False)
    if not isinstance(done, bool):
        raise RulesError("drums_rules.require_done must be true or false")
    term = r.get("terminal", "allowed")
    if term not in ("allowed", "blocked"):
        raise RulesError('drums_rules.terminal must be "allowed" or "blocked"')
    scope = r.get("scope", "any")
    if scope not in ("any", "strict", "expect_only"):
        raise RulesError('drums_rules.scope must be "any", "strict" or "expect_only"')
    if scope == "expect_only":
        sc = ((task or {}).get("evaluator") or {}).get("scope")
        if not isinstance(sc, dict) or sc.get("mode") != "expect_only":
            raise RulesError('drums_rules.scope "expect_only" needs evaluator.scope with mode "expect_only"')
        return Rules(require_done=done, terminal_blocked=term == "blocked", scope_strict=True, scope_expect_only=True)
    return Rules(require_done=done, terminal_blocked=term == "blocked", scope_strict=scope == "strict")


def scope_failed(audit: dict | None, expect_only: bool = False) -> bool:
    """Under scope "strict" (or "expect_only"): True when verify's audit does not show a clean scope check."""
    a = audit if isinstance(audit, dict) else {}
    sc = a.get("scope") if isinstance(a.get("scope"), dict) else None
    if not sc or sc.get("ran") is not True or sc.get("error"):
        return True
    if expect_only and sc.get("mode") != "expect_only":
        return True
    if any(sc.get(k) for k in ("changed", "created", "deleted")):
        return True
    return any(f in ("scope_violation", "scope_unchecked") for f in (a.get("flags") or []))


def setup_step() -> dict:
    return {"type": "execute", "parameters": {"command": ["bash", "-c", TERMINAL_SETUP_SCRIPT], "shell": False}}


def with_rule_setup(task: dict) -> dict:
    """The task as drumsd should create it: with terminal "blocked", TERMINAL_SETUP_SCRIPT appended to its config (once).
    Any other task is returned unchanged (the same object)."""
    rules = parse_rules(task)
    if not rules or not rules.terminal_blocked:
        return task
    config = task.get("config") or []
    if any(SETUP_MARK in str((s.get("parameters") or {}).get("command")) for s in config if isinstance(s, dict)):
        return task
    out = copy.deepcopy(task)
    out["config"] = [*config, setup_step()]
    return out


def detect_step() -> dict:
    return {"type": "execute", "command": ["bash", "-c", TERMINAL_DETECT_SCRIPT], "shell": False}


def parse_detect(output: str | None) -> list[str]:
    """The detector's reasons (empty: no terminal was used). Output without the detector's line counts as tampering."""
    for line in (output or "").splitlines():
        if line.startswith("drums-terminal:"):
            return [w for w in line[len("drums-terminal:"):].split() if w != "none"]
    return ["no_report"]


MODIFIERS = {"ctrl": "ctrl", "control": "ctrl", "ctl": "ctrl", "alt": "alt", "option": "alt", "win": "win", "super": "win",
             "meta": "win", "cmd": "win", "command": "win", "windows": "win"}


def terminal_key(keys: list[str]) -> bool:
    """True for a key combination that opens a terminal or GNOME's command runner: ctrl+alt+t, super+t, alt+f2."""
    ks = {MODIFIERS.get(k.strip().lower(), k.strip().lower()) for k in keys}
    return ("t" in ks and ({"ctrl", "alt"} <= ks or "win" in ks)) or ("f2" in ks and "alt" in ks)


def system_prompt_with_done(prompt: str) -> str:
    """The style's prompt with its closing sentence replaced by DONE_SENTENCE (the one the eval worker sends too)."""
    old = "When the task is complete, reply with a short message and no tool call."
    return prompt.replace(old, DONE_SENTENCE) if old in prompt else f"{prompt}\n{DONE_SENTENCE}"


def scripts_sha256() -> str:
    """sha256 of the two scripts; the eval worker's test pins the same value, so the two copies cannot drift."""
    return hashlib.sha256((TERMINAL_SETUP_SCRIPT + "\0" + TERMINAL_DETECT_SCRIPT).encode()).hexdigest()
