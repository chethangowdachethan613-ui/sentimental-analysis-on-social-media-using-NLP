async function analyze() {
    let text = document.getElementById("text").value;

    let res = await fetch("/predict", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({text: text})
    });

    let data = await res.json();

    document.getElementById("result").innerText = data.sentiment;
}