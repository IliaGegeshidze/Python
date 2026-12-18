console.log("Hello, World!");
const fs = require('fs');
const path = require('path');

const knowledgePath = path.join(__dirname, 'knowledge.json');
const knowledge = JSON.parse(fs.readFileSync(knowledgePath, 'utf8'));
console.log(knowledge);
