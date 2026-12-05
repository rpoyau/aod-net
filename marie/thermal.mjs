import {readFileSync} from "node:fs";

const digit = [0, 1, -1];
const cellsPerBoard = 100;
const bytesPerBoard = cellsPerBoard / 2;

function temperature(byte, cell) {
    const pair = (byte >>> ((cell % 2) * 4)) & 15;
    const low = digit[pair & 3];
    const high = digit[pair >>> 2];
    const label = low + 3 * high;
    if (!Number.isInteger(label) || label < -2 || label > 2)
        throw new Error("invalid packed thermal label");
    return label;
}

export function loadThermalFields(path) {
    const bytes = readFileSync(path);
    const end = bytes.indexOf(10);
    if (end < 0) throw new Error("missing thermal field header");
    const {format, names} = JSON.parse(bytes.subarray(0, end).toString("utf8"));
    const data = bytes.subarray(end + 1);
    if (format !== "marie.trit2.v1" || !Array.isArray(names) || !names.length ||
        !names.every(n => typeof n === "string" && n.length > 0) ||
        new Set(names).size !== names.length || data.length !== names.length * bytesPerBoard)
        throw new Error("invalid thermal field header or length");
    for (const byte of data) {
        temperature(byte, 0);
        temperature(byte, 1);
    }
    return {
        names,
        contact(cue, cell) {
            if (!Number.isInteger(cue) || cue < 0 || cue >= names.length ||
                !Number.isInteger(cell) || cell < 0 || cell >= cellsPerBoard)
                throw new RangeError("thermal coordinate out of bounds");
            return temperature(data[cue * bytesPerBoard + (cell >>> 1)], cell);
        },
    };
}
