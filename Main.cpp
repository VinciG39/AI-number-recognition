// Jednoduchý projekt na rozpoznávanie číslic pomocou neurónovej siete.
// Dataset je uložený ako 8x8 mriežka (64 vstupov) s labelom v tvare [0]..[9].

#include <fstream>
#include <string>
#include "NeuralNet.cpp"

struct DatasetEntry {
    // 64 hodnôt (0/1) z 8x8 mriežky
    std::vector<double> pixels;
    // Label číslice 0..9
    int label;
};

std::vector<DatasetEntry> loadData() {
    // Načíta súbor vo formáte:
    // [digit]
    // 0 1 0 1 0 1 0 1
    // ... (8 riadkov)
    // (prázdny riadok oddeľuje vzorky)
    std::ifstream file("dataset.txt");
    std::vector<DatasetEntry> dataset;
    DatasetEntry currentEntry;
    currentEntry.label = -1;
    std::string line;

    while (std::getline(file, line)) {
        // Riadok s labelom, napr. [0], [1], ...
        if (line.size() >= 3 && line[0] == '[' && line[2] == ']') {
            currentEntry.label = line[1] - '0';
            continue;
        }

        // Pixelové dáta: berieme iba znaky '0' a '1' (medzery ignorujeme)
        bool hasData = false;
        for (char c : line) {
            if (c == '0' || c == '1') {
                currentEntry.pixels.push_back(c - '0');
                hasData = true;
            }
        }

        // Prázdny riadok (alebo riadok bez 0/1) ukončí aktuálnu vzorku
        if (!hasData && !currentEntry.pixels.empty()) {
            dataset.push_back(currentEntry);
            currentEntry.pixels.clear();
            currentEntry.label = -1;
        }
    }

    if (!currentEntry.pixels.empty()) {
        dataset.push_back(currentEntry);
    }

    return dataset;
}

int main() {
    // 1) Načítaj dataset zo súboru
    auto dataset = loadData();
    
    if (dataset.empty()) {
        std::cerr << "Error: No data loaded! Check dataset.txt.\n";
        return 1;
    }

    std::cout << "Loaded " << dataset.size() << " digit samples.\n\n";

    // 2) Rozdeľ dataset na vstupy (pixels) a targety (one-hot vector)
    // One-hot: napr. pre číslo 3 -> [0,0,0,1,0,0,0,0,0,0]
    std::vector<std::vector<double>> data;
    std::vector<std::vector<double>> targets;
    for (const auto& entry : dataset) {
        data.push_back(entry.pixels);
        std::vector<double> target(10, 0.0);
        target[entry.label] = 1.0;
        targets.push_back(target);
    }

    // 3) Vytvor neurónovú sieť:
    // - 64 vstupov (8x8 pixel grid)
    // - 32 skrytých neurónov
    // - 10 výstupov (triedy 0-9)
    NeuralNet network({64, 32, 10});
    // 4) Trénuj sieť (epochs = počet prechodov cez dataset)
    std::cout << "Training neural network...\n\n";
    network.train(data, targets, 700);

    // Ulož model (váhy + biasy) po tréningu
    if (network.saveModel("model/model.txt")) {
        std::cout << "\nSaved model to model.txt\n";
    } else {
        std::cout << "\nWarning: could not save model to model.txt\n";
    }

    // 5) Vypíš predikcie na tréningových dátach
    network.printPredictions(data, targets);

    return 0;
}