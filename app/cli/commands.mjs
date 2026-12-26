// The commands of keyhole-cli, each with its flags and what its help says: the one place the command line is read by
// (args.mjs), its help is written from (help.mjs) and a shell completes it from (completion.mjs).

/** The flags that take a value: what it is, and the variable of the launch scripts that says the same (docs/setup.md). They
 *  are taken on every command, as a caller may give one set of them to several; a command's help names those it reads. */
export const VALUES = {
    "--ctx": { value: "TOKENS", env: "KEYHOLE_CTX" },
    "--port": { value: "N", env: "KEYHOLE_PORT" },
    "--ram-gb": { value: "N", env: "KEYHOLE_RAM_GB" },
    "--models": { value: "DIR", env: "KEYHOLE_MODELS" },
};
/** The short forms, and Windows' own way to ask for help. */
export const SHORT = { "-h": "--help", "-?": "--help", "/?": "--help", "-v": "--version", "-V": "--version", "-q": "--quiet", "-y": "--yes" };

const MODELS = "the folder of the models' files, else the app's setting, else models in Keyhole's folder";
const QUIET = "leaves its progress out; what came of it and what went wrong are said";
const CTX = "the context, in tokens, as 65536 or 64k; else the app's setting, else the most this PC holds of it";

/** Each command: `pc`, whether it reckons with this PC's parts (app/pc.mjs), which take a moment to read; its `name`; `also`,
 *  what other programs call it, for a hint alone; `takes`, the NAME after it as its usage shows it, "" where it takes none,
 *  and `lacks`, what is said where it must have one that is no model's; `says`, a line for the list of commands; `help`, its
 *  paragraphs; its `flags`; `examples`; and `wrong(on)`, what is wrong with a set of its flags together, or null. */
export const COMMANDS = [
    {
        pc: true, name: "list", also: ["ls", "models", "search"], takes: "",
        says: "the model files Keyhole runs: which are here, and which fit this PC",
        help: ["Lists every model file Keyhole runs: its name, its size, whether it is here (or how much of it), whether it fits this PC, and its short name, by which the other commands take it too.",
            "A file fits where VRAM and RAM hold all of its experts, so that no token waits for the drive.",
            "Below them stand the files of your own that Keyhole's window has by a name (\"Use own model\"): serve and tune take those too."],
        flags: { "--json": "the same for a program, with more of each file (docs/other-tools.md)", "--models": MODELS },
        examples: ["keyhole-cli list"],
    },
    {
        pc: true, name: "pull", also: ["download", "install", "get", "add", "fetch"], takes: "NAME",
        says: "downloads a file, with its drafting head and its vision file",
        help: ["Downloads a model file with what a start of it uses, its drafting head and its vision file, checks each by its SHA-256, and makes here what is made of them. What is here already is left as it is.",
            "NAME is one of the list's; nemochonk alone brings the file of NemoChonk-Nano that suits this PC's VRAM and RAM.",
            "Ctrl+C stops it; the next pull goes on from what came. Where the network drops, it goes on by itself once the network is back.",
            "Behind a proxy it goes by the one that HTTPS_PROXY names, as update does."],
        flags: { "--quiet": QUIET, "--json": "what it does as one JSON object a line on standard output (docs/other-tools.md)", "--models": MODELS },
        examples: ["keyhole-cli pull qwen4-35b-iq4xs", "keyhole-cli pull nemochonk", "keyhole-cli pull qwen4-35b-iq4xs --models \"D:\\My models\""],
    },
    {
        pc: true, name: "serve", also: ["run", "start", "up"], takes: "[NAME]",
        says: "serves a file to other programs at http://127.0.0.1:8080/v1",
        help: ["Serves a model file to this PC's other programs, as the app would start it, until Ctrl+C: OpenAI's API at http://127.0.0.1:8080/v1, Anthropic's at http://127.0.0.1:8080. Without NAME, the file the app would start.",
            "NAME is one of the list's, or the name a file of your own has in Keyhole's window (\"Use own model\").",
            "One engine runs at a time: beside the app's, or another serve, this one waits for it to end."],
        flags: { "--ctx": CTX, "--port": "the port; else the app's setting, else 8080", "--ram-gb": "the most RAM to lock for the model's experts, in GB; else reckoned for this PC",
            "--lan": "the network's other devices may use it too, with a key that this prints", "--json": "what it does as one JSON object a line on standard output (docs/other-tools.md), the engine's lines on standard error", "--models": MODELS },
        examples: ["keyhole-cli serve qwen4-35b-iq4xs", "keyhole-cli serve qwen4-35b-iq4xs --ctx 65536 --port 8099"],
    },
    {
        name: "status", also: ["ps", "running", "top"], takes: "",
        says: "what runs now: the engine, its model and address, a download",
        help: ["Says which model is served and where, whether it is loaded, and who started it, the app or keyhole-cli; another job of Keyhole's that an engine would wait for; and the downloads under way.",
            "Its exit status is 0 whatever runs: a program reads --json."],
        flags: { "--json": "the same for a program (docs/other-tools.md)", "--port": "where to look for an engine that was started another way; else the app's setting, else 8080", "--models": MODELS },
        examples: ["keyhole-cli status"],
    },
    {
        name: "stop", also: ["kill", "end", "quit", "down"], takes: "",
        says: "stops the engine that keyhole-cli serve runs",
        help: ["Asks the engine that keyhole-cli serve runs, in another terminal or for a program, to end, and waits until it has. Where none runs there is nothing to do, and that is no error.",
            "The app's own engine is stopped in the app."],
        flags: { "--json": "its outcome as one JSON object (docs/other-tools.md)" },
        examples: ["keyhole-cli stop"],
    },
    {
        name: "remove", also: ["rm", "delete", "del", "uninstall", "erase"], takes: "NAME",
        says: "deletes a file, and what only it used of the files here",
        help: ["Deletes a model file, and with it what its pull brought that no other file here uses: its drafting head, that head's 4-bit copy, its vision file. It lists them with their sizes and asks first.",
            "It is refused while an engine runs, which may read the file, and while the file is being downloaded. A pull brings it back."],
        flags: { "--yes": "deletes without the question, which needs a terminal", "--json": "its outcome as one JSON object (docs/other-tools.md); with --yes", "--models": MODELS },
        examples: ["keyhole-cli remove qwen4-35b-q5km"],
    },
    {
        pc: true, name: "tune", also: ["optimize"], takes: "[NAME]",
        says: "finds this card's own kernel shapes for a file, in a few minutes",
        help: ["Looks for the shapes of the GPU's kernels that this card runs a file fastest with, and keeps them where a session writes or reads faster with them. The output stays the same, bit for bit. Without NAME, the file the app would start.",
            "It takes a few minutes, with no engine running, and not on a laptop's battery. Ctrl+C stops it and changes nothing."],
        flags: { "--check": "judges a saved tune again, after a driver update say (under a minute)", "--forget": "drops the saved tune: the defaults run",
            "--share": "prints a report after it, and the link that shares it on GitHub", "--ctx": "the context of its session, in tokens; 32,768 unless told",
            "--quiet": QUIET, "--json": "what it does as one JSON object a line on standard output (docs/other-tools.md)", "--models": MODELS },
        examples: ["keyhole-cli tune qwen4-35b-iq4xs", "keyhole-cli tune --check"],
        wrong: on => on.has("--check") && on.has("--forget") ? "--check judges a saved tune and --forget drops it: give one of them"
            : on.has("--share") && on.has("--forget") ? "--share reports a tune and --forget makes none: give one of them"
            : on.has("--share") && on.has("--json") ? "--share prints a report for a person and --json lines for a program, both on standard output: give one of them" : null,
    },
    {
        name: "update", also: ["upgrade"], takes: "",
        says: "puts the newest release of Keyhole in place in this folder",
        help: ["Downloads the newest release of Keyhole, checks its SHA-256 and its signature with the project's own key, and moves its files into place in this folder; every move is undone where one fails. Your models, chats and settings stay as they are.",
            "It is for a release's folder: a clone is updated by git. Close the app and stop the engine first."],
        flags: { "--check": "only says whether a newer release is out", "--quiet": QUIET, "--json": "what it does as one JSON object a line on standard output (docs/other-tools.md)" },
        examples: ["keyhole-cli update --check", "keyhole-cli update"],
    },
    {
        name: "completion", also: ["complete", "autocomplete"], takes: "SHELL", lacks: "which shell? bash or powershell",
        says: "a script that completes commands and names at the Tab key",
        help: ["Prints the script by which a shell, bash or powershell, completes keyhole-cli's commands, flags and models' names at the Tab key. Its first lines say how the shell takes it at every start."],
        flags: {},
        examples: ["keyhole-cli completion bash", "keyhole-cli completion powershell"],
    },
];
