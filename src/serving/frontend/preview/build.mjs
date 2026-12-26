// Package the same file preview with its dependencies. No Flask, network,
// model artifacts or installed Node packages are needed to export it.
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const read = (file) => readFileSync(new URL(file, import.meta.url), "utf8");

export function buildPreview() {
    // Inline from the checked-in shell so the two forms share script order.
    // Replacement callbacks keep "$&" etc. in the bundled JavaScript literal.
    return read("index.html")
        .replace(/<link rel="stylesheet" href="([^"]+)">/g, (_, file) =>
            `<style>${read(file)}</style>`)
        .replace(/<script src="([^"]+)"><\/script>/g, (_, file) =>
            `<script>\n${read(file).replace(/<\/script/gi, "<\\/script")}\n</script>`);
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
    const output = new URL("../Dashboard-Preview.html", import.meta.url);
    writeFileSync(output, buildPreview());
    console.log(`Open ${output.href}`);
}
