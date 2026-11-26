import {loadThermalFields} from "./thermal.mjs";
import {constants, accessSync} from "node:fs";
import {resolve} from "node:path";
import {createInterface} from "node:readline";
import {fileURLToPath} from "node:url";
import {withMarie} from "../tests/marie-session.mjs";

const usage = "Usage: node marie/play.mjs HOST AOD_DEC_STDLIB";
const help = [
    "panel BOARD                    See and teach all 100 labels without touching.",
    "touch BOARD ROW COL            Feel and teach one tile. A HOT touch gives a jolt.",
    "recall BOARD                   Ask the net to describe that named board from memory.",
    "name ROW,COL,LABEL [...]       Ask the net to identify an unnamed panel from your clues.",
    "door BOARD R1 C1 R2 C2         Let the net choose a doorway, then touch its tile.",
    "stats                          Show contacts, HOT jolts and retained evidence.",
    "help | quit                    Show these instructions or end the session.",
].join("\n");
const labelNames = ["COLD", "COOL", "SAFE", "WARM", "HOT"];
const fileHere = path => fileURLToPath(new URL(path, import.meta.url));
const localOnly = 2;
const sharedOnly = 1;

// Keep the field behind an observation interface. Probes receive only a cue and coordinates.
function environment() {
    return loadThermalFields(fileHere("./fixtures/fields.t2"));
}

class InputError extends Error {}

function requireInput(condition, message) {
    if (!condition) throw new InputError(message);
}

function coordinate(row, column) {
    const valid = /^(?:[1-9]|10)$/;
    requireInput(valid.test(row) && valid.test(column), "Use row and column numbers from 1 to 10.");
    return (Number(row) - 1) * 10 + Number(column) - 1;
}

function position(cell) {
    return `${Math.floor(cell / 10) + 1},${cell % 10 + 1}`;
}

function label(value) {
    if (value === 9) return "UNKNOWN";
    const word = labelNames[value + 2];
    if (!word) throw new Error("Host returned an invalid thermal value.");
    return word;
}

function printGrid(words) {
    for (let i = 0; i < 100; i += 10) {
        console.log(`Row ${String(1 + i / 10).padStart(2)}  ${words.slice(i, i + 10).join(" ")}`);
    }
}

async function play(net) {
    const field = environment();
    const seen = new Set();
    let panels = 0, touches = 0, jolts = 0, doors = 0, safeDoors = 0;
    const boardCue = name => {
        const cue = field.names.indexOf(name);
        requireInput(cue >= 0, "Choose a listed board.");
        return cue;
    };

    async function observe(cue, cell, touch) {
        const value = field.contact(cue, cell);
        await net.ok(`teach ${cue} ${cell} ${value}`);
        seen.add(cue);
        if (touch) {
            touches++;
            if (value === 2) jolts++;
        }
        return value;
    }

    async function turn(line) {
        const [command, ...args] = line.split(/\s+/);
        if (command === "help") {
            requireInput(args.length === 0, "Use help alone.");
            console.log(help);
        } else if (command === "stats") {
            requireInput(args.length === 0, "Use stats alone.");
            const [observations, sharedSlots, localSlots, sharedUsed, localUsed, , , sharedEvictions, localEvictions] =
                await net.ok("stats");
            console.log(`Panels ${panels} | touches ${touches} | HOT jolts ${jolts} | safe crossings ${safeDoors}/${doors}`);
            console.log(`Net observations ${observations} | shared rows ${sharedUsed}/${sharedSlots}, evictions ${sharedEvictions} | named rows ${localUsed}/${localSlots}, evictions ${localEvictions}`);
        } else if (command === "panel" || command === "recall") {
            requireInput(args.length === 1, `Use ${command} BOARD.`);
            const cue = boardCue(args[0]);
            const words = [];
            for (let cell = 0; cell < 100; cell++) {
                const value = command === "panel" ? await observe(cue, cell, false)
                    : (await net.ok(`read ${cue} ${cell} ${localOnly}`))[0];
                words.push(label(value));
            }
            if (command === "panel") {
                panels++;
                console.log(`Panel instruction for ${args[0]}. Exposed 100 labels. Touches 0.`);
            } else {
                console.log(`Named recall for ${args[0]}. UNKNOWN ${words.filter(word => word === "UNKNOWN").length}/100. Touches 0.`);
            }
            printGrid(words);
        } else if (command === "touch") {
            requireInput(args.length === 3, "Use touch BOARD ROW COL.");
            const cue = boardCue(args[0]), cell = coordinate(args[1], args[2]);
            const value = await observe(cue, cell, true);
            console.log(`Touched ${args[0]} ${position(cell)}. ${label(value)}. HOT jolts ${jolts}.`);
        } else if (command === "name") {
            requireInput(args.length >= 1 && args.length <= 100, "Give 1 to 100 ROW,COL,LABEL clues.");
            const cells = [], labels = [];
            for (const clue of args) {
                const parts = clue.split(",");
                requireInput(parts.length === 3, "Use ROW,COL,LABEL for each clue.");
                const cell = coordinate(parts[0], parts[1]);
                requireInput(!cells.includes(cell), "Give each coordinate once.");
                const index = labelNames.indexOf(parts[2].toUpperCase());
                requireInput(index >= 0, "Use COLD, COOL, SAFE, WARM or HOT.");
                cells.push(cell);
                labels.push(index - 2);
            }
            if (!seen.size) {
                console.log("Name UNKNOWN. No board has been introduced.");
                return;
            }
            const cues = [...seen].sort((a, b) => a - b);
            const [winner, score, runner] = await net.ok(`name ${cues} ${cells} ${labels}`);
            if (winner !== -1 && !seen.has(winner)) throw new Error("Host selected an ineligible board.");
            console.log(`Name ${winner === -1 ? "UNKNOWN" : field.names[winner]}. Score ${score}. Runner-up ${runner}. Touches 0.`);
        } else if (command === "door") {
            requireInput(args.length === 5, "Use door BOARD R1 C1 R2 C2.");
            const cue = boardCue(args[0]), a = coordinate(args[1], args[2]), b = coordinate(args[3], args[4]);
            requireInput(a !== b, "Choose two different door coordinates.");
            const [choice, left, right] = await net.ok(`door ${cue} ${a} ${b} ${sharedOnly}`);
            if (choice !== a && choice !== b) throw new Error("Host selected an ineligible door.");
            console.log(`Shared prediction ${position(a)} ${label(left)}, ${position(b)} ${label(right)}. Chose ${position(choice)}.`);
            const value = await observe(cue, choice, true);
            doors++;
            if (value !== 2) safeDoors++;
            console.log(`Door contact ${position(choice)} ${label(value)}. ${value === 2 ? "HOT jolt." : "Crossed safely."} HOT jolts ${jolts}.`);
        } else {
            throw new InputError("Unknown command. Type help.");
        }
    }

    console.log("Hot Mary | 10 × 10 thermal fields");
    console.log("Boards: " + field.names.join(", "));
    console.log(help);
    const terminal = Boolean(process.stdin.isTTY && process.stdout.isTTY);
    const input = createInterface({input: process.stdin, output: process.stdout, terminal, prompt: "mary> "});
    try {
        if (terminal) input.prompt();
        for await (const raw of input) {
            const line = raw.trim();
            if (line === "quit") break;
            try {
                if (line) await turn(line);
            } catch (error) {
                if (!(error instanceof InputError)) throw error;
                console.log(`Input error. ${error.message}`);
            }
            if (terminal) input.prompt();
        }
    } finally {
        input.close();
    }
}

const args = process.argv.slice(2);
if (args.length === 1 && args[0] === "--help") {
    console.log(usage + "\n" + help);
} else if (args.length !== 2) {
    console.error(usage);
    process.exitCode = 2;
} else {
    try {
        const binary = resolve(args[0]);
        accessSync(binary, constants.X_OK);
        await withMarie(binary, fileHere("./gate.dec"), resolve(args[1]), 100, 500, play);
    } catch (error) {
        console.error(`Hot Mary stopped. ${error.message}`);
        process.exitCode = 1;
    }
}
