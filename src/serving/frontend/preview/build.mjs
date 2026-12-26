// Package the same file preview with its dependencies. No Flask, network,
// model artifacts or installed Node packages are needed to export it.
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

export function buildPreview() {
    // Replace only the local asset URLs in the checked-in shell. Encoding the
    // original bytes keeps JS and CSS out of the HTML parser entirely.
    const shell = readFileSync(new URL("index.html", import.meta.url), "utf8");
    return shell.replace(/\b(src|href)="([^"]+\.(js|css))"/g, (_, attr, file, ext) => {
        const mime = ext === "js" ? "text/javascript" : "text/css";
        const bytes = readFileSync(new URL(file, import.meta.url));
        return `${attr}="data:${mime};base64,${bytes.toString("base64")}"`;
    });
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
    const output = new URL("../Dashboard-Preview.html", import.meta.url);
    writeFileSync(output, buildPreview());
    console.log(`Open ${output.href}`);
}
