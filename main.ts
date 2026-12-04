import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

type Puzzle = { rows: number[][]; cols: number[][] };
type Line = { length: number; runs: number[]; full: bigint; cachePrefix: string };
type Forces = [black: bigint, white: bigint] | null;
type Guess = { uncertainty: number; row: number; col: number; preferBlack: boolean };

const bit = (position: number): bigint => 1n << BigInt(position);
const total = (values: number[]): number => values.reduce((sum, n) => sum + n, 0);

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split(/\r\n?|\n/);
  function numbers(line: string): number[] {
    const tokens = line.trim().split(/\s+/);
    if (!tokens.every(token => /^[+-]?\d+$/.test(token))) {
      throw new Error("expected space-separated integers in " + JSON.stringify(line));
    }
    const values = tokens.map(Number);
    if (!values.every(Number.isSafeInteger)) throw new Error("integer out of range");
    return values;
  }
  const dimensions = numbers(lines[0]);
  const [width, height] = dimensions;
  if (dimensions.length !== 2 || Math.min(width, height) < 1 ||
      lines.length !== 1 + height + width) {
    throw new Error("expected width and height, then one clue per row and column");
  }
  function clue(line: string, length: number): number[] {
    const runs = numbers(line);
    if (runs.length === 1 && runs[0] === 0) return [];
    if (runs.some(n => n < 1) || total(runs) + runs.length - 1 > length) {
      throw new Error("invalid clue " + JSON.stringify(line) + " for length " + length);
    }
    return runs;
  }
  const rows = lines.slice(1, 1 + height).map(s => clue(s, width));
  const cols = lines.slice(1 + height).map(s => clue(s, height));
  if (total(rows.map(total)) !== total(cols.map(total))) {
    throw new Error("row and column clues require different totals of filled cells");
  }
  return { rows, cols };
}

// Bit i in a cell mask denotes cell i. In a prefix or suffix it denotes the
// boundary before that cell, so placing a run advances by its length.
function lineForces(line: Line, black: bigint, white: bigint): Forces {
  const { length, runs, full } = line;
  if (!runs.length) return black ? null : [0n, full];
  const canWhite = full ^ black;
  const canBlack = full ^ white;
  const longest = Math.max(...runs);
  const fits = [0n, canBlack];
  for (let size = 2; size <= longest; size++) {
    fits.push(fits[size - 1] & (canBlack >> BigInt(size - 1)));
  }

  const whiteEnds = canWhite << 1n;
  function extendRight(seeds: bigint): bigint {
    // Carries from the seed bits propagate across consecutive white edges.
    const allowed = seeds | whiteEnds;
    return ((allowed + seeds) ^ allowed ^ seeds) >> 1n;
  }
  const prefix = [extendRight(1n)];
  const starts: bigint[] = [];
  for (let j = 0; j < runs.length; j++) {
    const size = runs[j];
    const before = j ? (prefix[j] << 1n) & whiteEnds : prefix[j];
    const candidates = before & fits[size];
    if (!candidates) return null;
    starts.push(candidates);
    prefix.push(extendRight(candidates << BigInt(size)));
  }
  const endBit = bit(length);
  if (!(prefix[runs.length] & endBit)) return null;

  // Each jump can cross a white gap of 1, 2, 4, ... cells in the reverse pass.
  const jumps: [bigint, bigint][] = [];
  let allowed = canWhite;
  for (let step = 1n; allowed; step *= 2n) {
    jumps.push([step, allowed]);
    allowed &= allowed >> step;
  }
  function extendLeft(seeds: bigint): bigint {
    for (const [step, mask] of jumps) seeds |= (seeds >> step) & mask;
    return seeds;
  }
  let suffix = extendLeft(endBit);
  let whiteSupport = prefix[runs.length] & (suffix >> 1n);
  const bySize: bigint[] = Array(longest + 1).fill(0n);
  for (let j = runs.length - 1; j >= 0; j--) {
    const size = runs[j];
    const ends = j === runs.length - 1 ? suffix : (suffix >> 1n) & canWhite;
    const viable = starts[j] & (ends >> BigInt(size));
    bySize[size] |= viable;
    suffix = extendLeft(viable);
    whiteSupport |= prefix[j] & (suffix >> 1n);
  }
  let blackSupport = 0n, active = 0n;
  for (let size = longest; size >= 1; size--) {
    active |= bySize[size];
    blackSupport |= active << BigInt(size - 1);
  }
  return [full ^ (whiteSupport & canWhite), full ^ blackSupport];
}

const lineCache = new Map<string, Forces>();
function cachedForces(line: Line, black: bigint, white: bigint): Forces {
  const key = line.cachePrefix + black.toString(16) + "/" + white.toString(16);
  const found = lineCache.get(key);
  if (found !== undefined) {
    lineCache.delete(key);
    lineCache.set(key, found);
    return found;
  }
  const result = lineForces(line, black, white);
  if (lineCache.size === 32768) lineCache.delete(lineCache.keys().next().value!);
  lineCache.set(key, result);
  return result;
}

type RunWindow = {
  start: number; end: number;
  fits: boolean[]; before: boolean[]; after: boolean[];
  weights: Float64Array; forward: Float64Array; suffix: Float64Array;
};

class WeightedLine {
  length: number;
  count: number;
  blocks: RunWindow[] = [];
  leading: Float64Array;
  trailing: Float64Array;

  constructor(line: Line, black: bigint, white: bigint) {
    const { length, runs } = line;
    this.length = length;
    // Start each run at its leftmost position. All placements add a
    // nondecreasing sequence of offsets, one per run.
    this.count = runs.length ? length - total(runs) - runs.length + 2 : 0;
    this.leading = new Float64Array(this.count);
    this.trailing = new Float64Array(this.count);
    let start = 0, end = 0;
    for (const size of runs) {
      end = start + size;
      const span = (bit(size) - 1n) << BigInt(start);
      const fits = [], before = [], after = [];
      for (let k = 0; k < this.count; k++) {
        fits.push(!(white & (span << BigInt(k))));
        before.push(!((black << 1n) & bit(start + k)));
        after.push(!(black & bit(end + k)));
      }
      this.blocks.push({ start, end, fits, before, after,
        weights: new Float64Array(this.count), forward: new Float64Array(this.count),
        suffix: new Float64Array(this.count) });
      start = end + 1;
    }
    for (let k = 0; k < this.count; k++) {
      this.leading[k] = Number(!(black & (bit(k) - 1n)));
      this.trailing[k] = Number(!(black >> BigInt(end + k)));
    }
  }

  probabilities(odds: number[]): Float64Array {
    const result = new Float64Array(this.length);
    if (!this.blocks.length) return result;
    const products = new Float64Array(this.length + 1);
    products[0] = 1;
    for (let i = 0; i < this.length; i++) products[i + 1] = products[i] * odds[i];
    let previous = this.leading;
    for (let j = 0; j < this.blocks.length; j++) {
      const block = this.blocks[j];
      let prefix = 0;
      for (let k = 0; k < this.count; k++) {
        const weight = block.fits[k] ? products[block.end + k] / products[block.start + k] : 0;
        block.weights[k] = weight;
        if (j === 0) {
          block.forward[k] = this.leading[k] * weight;
        } else {
          prefix = block.before[k] ? prefix + previous[k] : 0;
          block.forward[k] = prefix * weight;
        }
      }
      previous = block.forward;
    }

    let suffix = this.trailing;
    // Match Python 3.13's compensated float sum when normalizing probabilities.
    let normalizer = 0, correction = 0;
    for (let k = 0; k < this.count; k++) {
      const term = previous[k] * suffix[k];
      const next = normalizer + term;
      correction += normalizer >= term ? (normalizer - next) + term : (term - next) + normalizer;
      normalizer = next;
    }
    if (correction && Number.isFinite(correction)) normalizer += correction;
    const changes = new Float64Array(this.length + 1);
    for (let j = this.blocks.length - 1; j >= 0; j--) {
      const block = this.blocks[j];
      if (j < this.blocks.length - 1) {
        const following = this.blocks[j + 1].weights;
        let sum = 0;
        for (let k = this.count - 1; k >= 0; k--) {
          sum = block.after[k] ? sum + suffix[k] * following[k] : 0;
          block.suffix[k] = sum;
        }
        suffix = block.suffix;
      }
      for (let k = 0; k < this.count; k++) {
        const mass = block.forward[k] * suffix[k];
        changes[block.start + k] += mass;
        changes[block.end + k] -= mass;
      }
    }
    let sum = 0;
    for (let x = 0; x < this.length; x++) {
      sum += changes[x];
      result[x] = sum / normalizer;
    }
    return result;
  }
}

function updateMessages(lines: WeightedLine[], incoming: Float64Array[], old: Float64Array[]): void {
  for (let i = 0; i < lines.length; i++) {
    const odds = incoming.map(cross => cross[i]);
    const probabilities = lines[i].probabilities(odds);
    for (let k = 0; k < odds.length; k++) {
      const p = probabilities[k];
      let outgoing: number;
      if (p <= 1e-9) outgoing = 0.001;
      else if (p >= 1 - 1e-9) outgoing = 1000;
      else outgoing = Math.max(0.001, Math.min(1000, p / ((1 - p) * odds[k])));
      // Remove the incoming evidence above and damp the reply to the other axis.
      old[i][k] = Math.sqrt(old[i][k] * outgoing);
    }
  }
}

function bitCount(mask: bigint): number {
  let count = 0;
  while (mask) {
    mask &= mask - 1n;
    count++;
  }
  return count;
}

type SearchState = { black: bigint[]; white: bigint[]; dirty: number[]; index: number };
class WorkLimit extends Error {}

class Solver {
  height: number;
  width: number;
  lines: Line[];
  crossBase: number[];
  crossBit: bigint[];
  bitIndex = new Map<bigint, number>();
  remaining = 110_000;
  candidate: bigint[];

  constructor({ rows, cols }: Puzzle) {
    this.height = rows.length;
    this.width = cols.length;
    this.lines = [...rows, ...cols].map((runs, i) => {
      const length = i < this.height ? this.width : this.height;
      return { length, runs, full: bit(length) - 1n, cachePrefix: length + ":" + runs.join(",") + "/" };
    });
    this.crossBase = this.lines.map((_, i) => i < this.height ? this.height : 0);
    this.crossBit = this.lines.map((_, i) => bit(i < this.height ? i : i - this.height));
    for (let i = 0; i < Math.max(this.height, this.width); i++) this.bitIndex.set(bit(i), i);
    this.candidate = Array(this.height).fill(0n);
  }

  propagate(black: bigint[], white: bigint[], dirty: number[]): boolean {
    const queue = dirty.slice();
    const queued = new Uint8Array(this.lines.length);
    for (const i of queue) queued[i] = 1;
    for (let head = 0; head < queue.length; head++) {
      if (this.remaining === 0) throw new WorkLimit();
      this.remaining--;
      const i = queue[head];
      queued[i] = 0;
      const forced = cachedForces(this.lines[i], black[i], white[i]);
      if (forced === null) return false;
      for (let color = 0; color < 2; color++) {
        const board = color === 0 ? black : white;
        let changed = forced[color] & ~board[i];
        board[i] = forced[color];
        while (changed) {
          const low = changed & -changed;
          changed ^= low;
          const cross = this.crossBase[i] + this.bitIndex.get(low)!;
          board[cross] |= this.crossBit[i];
          if (!queued[cross]) {
            queued[cross] = 1;
            queue.push(cross);
          }
        }
      }
    }
    return true;
  }

  chooseCell(black: bigint[], white: bigint[]): [number, number] | null {
    const unknown = this.lines.map((line, i) => line.full ^ (black[i] | white[i]));
    const counts = unknown.map(bitCount);
    let line = -1;
    for (let i = 0; i < counts.length; i++) {
      if (counts[i] && (line < 0 || counts[i] < counts[line])) line = i;
    }
    if (line < 0) return null;
    let best = -1, remaining = unknown[line];
    while (remaining) {
      const low = remaining & -remaining;
      remaining ^= low;
      const cross = this.crossBase[line] + this.bitIndex.get(low)!;
      if (best < 0 || counts[cross] < counts[best]) best = cross;
    }
    return line < this.height ? [line, best] : [best, line];
  }

  *guessOrders(black: bigint[], white: bigint[]): Generator<Guess[]> {
    const lines = this.lines.map((line, i) => new WeightedLine(line, black[i], white[i]));
    const rowLines = lines.slice(0, this.height), colLines = lines.slice(this.height);
    const rowOdds = rowLines.map(() => new Float64Array(this.width).fill(1));
    const colOdds = colLines.map(() => new Float64Array(this.height).fill(1));
    for (let sweep = 1; sweep <= 96; sweep++) {
      updateMessages(rowLines, colOdds, rowOdds);
      updateMessages(colLines, rowOdds, colOdds);
      if (sweep !== 40 && sweep !== 96) continue;
      const priority: Guess[] = [];
      this.candidate = black.slice(0, this.height);
      for (let row = 0; row < this.height; row++) {
        const known = black[row] | white[row];
        for (let x = 0; x < this.width; x++) {
          const col = this.height + x;
          if (known & this.crossBit[col]) continue;
          const odds = rowOdds[row][x] * colOdds[x][row];
          const preferBlack = odds > 1;
          priority.push({ uncertainty: Math.min(odds, 1 / odds), row, col, preferBlack });
          if (preferBlack) this.candidate[row] |= this.crossBit[col];
        }
      }
      priority.sort((a, b) => a.uncertainty - b.uncertainty || a.row - b.row || a.col - b.col);
      yield priority;
    }
  }

  search(initialBlack: bigint[], initialWhite: bigint[], priority: Guess[] | null,
         nodeLimit = Infinity): bigint[] | null {
    const stack: SearchState[] = [{
      black: initialBlack.slice(), white: initialWhite.slice(), dirty: [], index: 0,
    }];
    let visited = 0;
    while (stack.length) {
      if (visited === nodeLimit) return null;
      visited++;
      const state = stack.pop()!;
      const { black, white } = state;
      if (!this.propagate(black, white, state.dirty)) continue;
      let index = state.index;
      let row: number, col: number, preferBlack: boolean;
      if (priority === null) {
        const choice = this.chooseCell(black, white);
        if (choice === null) return black.slice(0, this.height);
        [row, col] = choice;
        preferBlack = true;
      } else {
        while (index < priority.length) {
          const guess = priority[index];
          if (!((black[guess.row] | white[guess.row]) & this.crossBit[guess.col])) break;
          index++;
        }
        if (index === priority.length) return black.slice(0, this.height);
        ({ row, col, preferBlack } = priority[index++]);
      }
      const dirty = [row, col];
      const otherBlack = black.slice(), otherWhite = white.slice();
      const other = preferBlack ? otherWhite : otherBlack;
      const first = preferBlack ? black : white;
      for (const board of [other, first]) {
        board[row] |= this.crossBit[col];
        board[col] |= this.crossBit[row];
      }
      stack.push({ black: otherBlack, white: otherWhite, dirty, index });
      stack.push({ black, white, dirty, index });
    }
    throw new Error("the clues have no solution");
  }

  solve(): bigint[] {
    const black: bigint[] = Array(this.lines.length).fill(0n);
    const white = black.slice();
    if (!this.propagate(black, white, this.lines.map((_, i) => i))) {
      throw new Error("the clues have no solution");
    }
    this.candidate = black.slice(0, this.height);
    let unknown = 0;
    for (let y = 0; y < this.height; y++) {
      unknown += bitCount(this.lines[y].full ^ (black[y] | white[y]));
    }
    if (unknown <= 128 || Math.max(this.height, this.width) > 70) {
      return this.search(black, white, null)!;
    }
    let nodeLimit = 3000;
    for (const priority of this.guessOrders(black, white)) {
      const grid = this.search(black, white, priority, nodeLimit);
      if (grid !== null) return grid;
      nodeLimit = Infinity;
    }
    throw new Error("search ended without a result");
  }
}

function solvePuzzle(text: string, id: string): string {
  const solver = new Solver(parsePuzzle(text));
  let grid: bigint[];
  try {
    grid = solver.solve();
  } catch (error) {
    if (!(error instanceof WorkLimit)) throw error;
    process.stderr.write(id + ": search budget exhausted; writing an unverified candidate\n");
    grid = solver.candidate;
  }
  const rows = grid.map(mask => {
    let row = "";
    for (let x = 0; x < solver.width; x++) row += mask & bit(x) ? "#" : ".";
    return row;
  });
  return rows.join("\n") + "\n";
}

function main(): void {
  const input = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const output = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  for (let i = 1; i <= 10; i++) {
    const id = "i" + String(i).padStart(3, "0");
    const file = join(input, id, "puzzle.txt");
    const answer = solvePuzzle(readFileSync(file, "utf8"), id);
    const dir = join(output, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, "solution.txt"), answer, "utf8");
  }
}

main();
