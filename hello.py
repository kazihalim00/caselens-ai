print("Hello python")

term = "variable"

print(f"Today: {term}")

learned = False
definition = None

print(learned,definition)

if(learned):
    print("Complete")
else:
    print("Not yet")    

if term == "variable" and not learned:
    print("Time to fly")

tags = ["Python", "JS"]

tags.append("API")

print(len(tags))
print("API" in tags)

note = {
    "term":"variable",
    "definition":"A name that store value."
    }
print(note["definition"])

notes = [
    {
        "id": 1,
        "term": "variable",
        "definition": "A name that store value",
        "js_equivalent": "let/const",
        "tags": ["Python","Basics"],
        "learned": True
    },
    {
        "id": 2,
        "term": "list",
        "definition": "An ordered collection of value",
        "js_equivalent": "array",
        "tags": ["Python", "Data"],
        "learned": True
    },
    {
        "id": 3,
        "term": "dict",
        "definition": "A javascript object",
        "js_equivalent": "object",
        "tags": ["Python", "Data"],
        "learned": False
    },
    {
        "id": 4,
        "term": "function",
        "definition": "A reusable block of code define with def.",
        "js_equivalent": "function",
        "tags": ["Python", "Basics"],
        "learned": False
    },

]

for note in notes:
    print(note["term"])

q = "LI"

for note in notes:
    if q.lower() in note["term"].lower():
        print(f"Found: {note["term"]}")

def findTerm(notes:list, name:str):
    for note in notes:
        if note["term"] == name:
            return note 

print(findTerm(notes,"dict"))
print(findTerm(notes,"canada"))