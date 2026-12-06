console.log("Hello Js");

const term = "variable";

console.log(`Today: ${term}`);

let learned = false;
let definition = null;

console.log(learned, definition);

if (learned) {
    console.log("Complete");
} else {
    console.log("Not Yet");

}

if (term === "variable" && !learned) {
    console.log("Time to fly");
}

const tags = ["Python", "JS"];
tags.push("API");
console.log(tags.length);
console.log(tags.includes("API"));

const note = {
    term: "variable",
    definition: "A name that store value"
};

console.log(note.definition);

const notes = [
    {
        id: 1,
        term: "variable",
            definition: "A name that store value",
        js_equivalent: "let/const",
            tags: ["Python","Basics"],
        learned: true
    },
    {
        id: 2,
        term: "list",
        definition: "An ordered collection of value",
        js_equivalent: "array",
        tags:["Python", "Data"],
        learned: true
    },
    {
        id: 3,
        term: "dict",
        definition: "A javascript object",
        js_equivalent: "object",
        tags: ["Python", "Data"],
        learned: false
    },
    {
        id: 4,
        term: "function",
        definition: "A reusable block of code define with def.",
        js_equivalent: "function",
        tags: ["Python", "Basics"],
        learned: false,
    },
]

for (const note of notes) {
    console.log(note.term);
}

const q = "LI";

for (const note of notes) {
    if (note.term.toLowerCase().includes(q.toLowerCase())) {
        console.log("Found: ", note.term);
    }
}


function findTerm(notes, name) {
    for (const note of notes) {
        if (note.term == name) {
            return note;
        }
    }
}

console.log(findTerm(notes, "dict"));