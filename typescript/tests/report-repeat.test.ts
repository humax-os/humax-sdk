import { existsSync, readFileSync } from "node:fs";
import { describe, it, expect } from "vitest";
import { repeatLines } from "../src/report.js";
import type { Comparison } from "../src/types.js";
it("reads content-free repeat counts without changing a gate or exporting private payloads",()=>{
 const cmp={repeat_counts:{fixed:0,regressed:1,now_flaky:2,still_failing:3},repeat_changes:{input:"PRIVATE",answer_sha256:"PRIVATE"}} as unknown as Comparison;
 const lines=repeatLines(cmp).join("\n");
 expect(lines).toContain("Now flaky, read these: 2");expect(lines).not.toContain("PRIVATE");
 expect(repeatLines({} as Comparison).join()).toContain("unavailable");
 expect(repeatLines({repeat_counts:{fixed:true}} as unknown as Comparison).join()).toContain("unavailable");
});

// Shared parity fixture with the Python SDK test_repeat_report_parity.py.
const MONOREPO_FIXTURE = new URL("../../aq-sdk/tests/fixtures/repeat-report-parity.json", import.meta.url);
const PUBLIC_REPO_FIXTURE = new URL("../../python/tests/fixtures/repeat-report-parity.json", import.meta.url);
const FIXTURE = existsSync(MONOREPO_FIXTURE) ? MONOREPO_FIXTURE : PUBLIC_REPO_FIXTURE;
const CASES = (JSON.parse(readFileSync(FIXTURE, "utf-8")) as { cases: { name: string; comparison: unknown; lines: string[] }[] }).cases;
describe("repeat lines match the Python SDK", () => {
  it.each(CASES.map((c) => [c.name, c] as const))("%s", (_name, c) => {
    const cmp = structuredClone(c.comparison) as Comparison;
    const lines = repeatLines(cmp);
    expect(lines).toEqual(c.lines);
    expect(cmp).toEqual(c.comparison);
    expect(lines.join("\n")).not.toContain("PRIVATE");
    expect(lines.join("\n")).not.toContain("f".repeat(64));
  });
  it("covers lists, truncation and a count that does not match its list", () => {
    const texts = CASES.map((c) => c.lines.join("\n"));
    expect(texts.some((t) => t.includes("First 10 shown"))).toBe(true);
    expect(texts.some((t) => t.includes("Question details unavailable."))).toBe(true);
    expect(texts.some((t) => t.includes("Repeat change lists unavailable"))).toBe(true);
  });
});
