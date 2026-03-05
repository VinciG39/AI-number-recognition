// Jednoduchá feed-forward neurónová sieť (MLP) so sigmoid aktiváciou.
// Podporuje:
// - forward pass (výpočet výstupu)
// - backward pass (backprop) + update váh
// - tréning cez loss

#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>

// RNG pre inicializáciu váh (náhodné hodnoty v rozsahu -1..1)
std::mt19937 generator(std::random_device{}());
std::uniform_real_distribution<> randomWeight(-1.0, 1.0);

// Sigmoid aktivácia: mapuje reálne číslo do (0,1)
double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// Derivácia sigmoidu vyjadrená cez už vypočítaný output:
// sigmoid'(x) = out * (1 - out)
double sigmoidDerivative(double output) {
    return output * (1.0 - output);
}


struct Neuron {
    // Váhy na vstupy z predchádzajúcej vrstvy (weights.size() = počet neurónov v predchádzajúcej vrstve)
    std::vector<double> weights;
    // Bias (konštanta pridaná k váženému súčtu)
    double bias = 0.0;
    // Output neurónu po aktivácii (sigmoid)
    double output = 0.0;
    // Delta = "chybový signál" používaný pri backprop (gradient)
    double delta = 0.0;
};

class NeuralNet {
private:
    // Learning rate: ako veľké kroky robíme pri učení
    double learningRate = 0.1;
    // layers[layerIdx][neuronIdx]
    std::vector<std::vector<Neuron>> layers;

    // Vráti index najväčšej hodnoty (argmax). Používa sa na "predikovanú triedu".
    int findMaxIndex(const std::vector<double>& values) {
        int maxIndex = 0;
        for (size_t i = 1; i < values.size(); i++) {
            if (values[i] > values[maxIndex]) {
                maxIndex = i;
            }
        }
        return maxIndex;
    }

public:
    NeuralNet(std::vector<int> layerSizes) {
        // Inicializácia vrstiev podľa layerSizes, napr. {64, 32, 10}
        // layer 0: vstupná (nemá váhy, iba output = vstup)
        // layer i>0: má váhy na predchádzajúcu vrstvu + bias
        for (size_t i = 0; i < layerSizes.size(); i++) {
            layers.push_back(std::vector<Neuron>(layerSizes[i]));

            if (i > 0) {
                for (auto& neuron : layers[i]) {
                    // Pre každý neurón nastav váhy na všetky neuróny z predchádzajúcej vrstvy
                    neuron.weights.resize(layerSizes[i - 1]);
                    for (auto& weight : neuron.weights) {
                        weight = randomWeight(generator);
                    }
                    // Bias tiež inicializuj náhodne
                    neuron.bias = randomWeight(generator);
                }
            }
        }
    }

    std::vector<double> forward(const std::vector<double>& inputs) {
        // FORWARD PASS:
        // 1) vlož vstupy do vrstvy 0 ako output
        for (size_t i = 0; i < inputs.size(); i++) {
            layers[0][i].output = inputs[i];
        }

        // 2`) pre každú ďalšiu vrstvu: vypočítaj vážený súčet + bias a prežeň sigmoidom
        for (size_t layerIdx = 1; layerIdx < layers.size(); layerIdx++) {
            for (auto& neuron : layers[layerIdx]) {
                double sum = neuron.bias;
                
                for (size_t j = 0; j < layers[layerIdx - 1].size(); j++) {
                    sum += layers[layerIdx - 1][j].output * neuron.weights[j];
                }
                
                neuron.output = sigmoid(sum);
            }
        }

        // 3) vráť výstup poslednej vrstvy
        std::vector<double> outputs;
        for (auto& neuron : layers.back()) {
            outputs.push_back(neuron.output);
        }
        return outputs;
    }

    void backward(const std::vector<double>& targets) {
        // BACKPROP = učenie siete.
        // 1) zistí chybu na výstupe (delta)
        // 2) prenesie túto chybu dozadu do skrytých vrstiev
        // 3) podľa delty upraví váhy a biasy

        // 1) Výstupná vrstva: pre každý výstupný neurón spočítaj delta (ako veľmi je vedľa)
        auto& outputLayer = layers.back();
        for (size_t i = 0; i < outputLayer.size(); i++) {
            // error = predikcia - target
            double error = outputLayer[i].output - targets[i];

            // delta = error "pretlačený" cez deriváciu sigmoidu
            outputLayer[i].delta = error * sigmoidDerivative(outputLayer[i].output);
        }

        // 2) Skryté vrstvy: delta sa ráta z delty nasledujúcej vrstvy (cez váhy)
        // (vrstva 0 je vstup, tam delta nepotrebujeme)
        for (int layerIdx = static_cast<int>(layers.size()) - 2; layerIdx > 0; layerIdx--) {
            for (size_t j = 0; j < layers[layerIdx].size(); j++) {
                double error = 0.0;

                // Spočítaj, koľko "viny" ide cez všetky spoje do ďalšej vrstvy
                for (auto& nextNeuron : layers[layerIdx + 1]) {
                    error += nextNeuron.weights[j] * nextNeuron.delta;
                }

                // Z error sprav delta cez deriváciu aktivácie
                layers[layerIdx][j].delta = error * sigmoidDerivative(layers[layerIdx][j].output);
            }
        }

        // 3) Update váh a biasov: ak je delta veľká, sprav väčšiu zmenu
        for (size_t layerIdx = 1; layerIdx < layers.size(); layerIdx++) {
            for (auto& neuron : layers[layerIdx]) {
                for (size_t j = 0; j < layers[layerIdx - 1].size(); j++) {
                    neuron.weights[j] -= learningRate * neuron.delta * layers[layerIdx - 1][j].output;
                }
                neuron.bias -= learningRate * neuron.delta;
            }
        }
    }

    void train(const std::vector<std::vector<double>>& inputs,const std::vector<std::vector<double>>& targets,int epochs) {
        // TRAINING LOOP:
        // Pre každý epoch prejdeme všetky vzorky a spravíme:
        // forward -> spočítaj loss -> backward (update váh)
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0.0;

            for (size_t i = 0; i < inputs.size(); i++) {
                auto output = forward(inputs[i]);
                
                // MSE loss (mean squared error) cez všetky výstupy
                for (size_t j = 0; j < output.size(); j++) {
                    totalLoss += pow(output[j] - targets[i][j], 2);
                }
                
                // Backprop upraví váhy podľa aktuálnej vzorky
                backward(targets[i]);
            }
            if (epoch % 100 == 0) {
                int correct = 0;
                for (size_t i = 0; i < inputs.size(); i++) {
                    // Správne je, keď argmax(output) == argmax(target)
                    if (findMaxIndex(forward(inputs[i])) == findMaxIndex(targets[i])) {
                        correct++;
                    }
                }
                
                double accuracy = 100.0 * correct / inputs.size();
                std::cout << "Epoch " << epoch 
                          << " | Loss: " << totalLoss / inputs.size() 
                          << " | Accuracy: " << accuracy << "%\n";
            }
        }
    }

    void printPredictions(const std::vector<std::vector<double>>& inputs,const std::vector<std::vector<double>>& targets) {
        // Vypíše pre každú vzorku: skutočný label, predikovaný label a confidence (max výstup)
        std::cout << "\n=== Predictions ===\n";
        
        for (size_t i = 0; i < inputs.size(); i++) {
            auto output = forward(inputs[i]);
            int predicted = findMaxIndex(output);
            int actual = findMaxIndex(targets[i]);
            
            std::cout << "Sample " << i 
                      << " | Actual: " << actual 
                      << " | Predicted: " << predicted 
                      << " | Confidence: " << output[predicted] << "\n";
        }
    }

    // Uloží architektúru + váhy + biasy do súboru (aby si model vedel použiť neskôr bez tréningu)
    bool saveModel(const std::string& filePath) const {
        std::ofstream out(filePath);
        if (!out) {
            return false;
        }

        // Jednoduchý textový formát
        out << "NN_MODEL_V1\n";
        out << std::setprecision(17);
        out << learningRate << "\n";
        out << layers.size() << "\n";
        for (size_t i = 0; i < layers.size(); i++) {
            if (i) out << ' ';
            out << layers[i].size();
        }
        out << "\n";

        // Pre každú vrstvu okrem vstupnej uložíme: bias a potom všetky váhy neurónu
        for (size_t layerIdx = 1; layerIdx < layers.size(); layerIdx++) {
            for (const auto& neuron : layers[layerIdx]) {
                out << neuron.bias;
                for (double w : neuron.weights) {
                    out << ' ' << w;
                }
                out << "\n";
            }
        }

        return true;
    }

    // Načíta architektúru + váhy + biasy zo súboru a prepíše aktuálnu sieť
    bool loadModel(const std::string& filePath) {
        std::ifstream in(filePath);
        if (!in) {
            return false;
        }

        // Skús načítať magic header
        std::string header;
        in >> header;
        if (!in) {
            return false;
        }

        if (header != "NN_MODEL_V1") {
            // Ak súbor nemá header (starý formát), vráť false
            return false;
        }

        double loadedLearningRate = 0.0;
        size_t numLayers = 0;
        in >> loadedLearningRate;
        in >> numLayers;
        if (!in || numLayers < 2) {
            return false;
        }

        std::vector<int> layerSizes(numLayers);
        for (size_t i = 0; i < numLayers; i++) {
            in >> layerSizes[i];
        }
        if (!in) {
            return false;
        }

        // Prebuildni vrstvy podľa načítanej architektúry
        learningRate = loadedLearningRate;
        layers.clear();
        layers.reserve(layerSizes.size());

        for (size_t i = 0; i < layerSizes.size(); i++) {
            layers.push_back(std::vector<Neuron>(layerSizes[i]));

            if (i > 0) {
                for (auto& neuron : layers[i]) {
                    neuron.weights.resize(layerSizes[i - 1]);
                }
            }
        }

        // Načítaj biasy a váhy
        for (size_t layerIdx = 1; layerIdx < layers.size(); layerIdx++) {
            for (auto& neuron : layers[layerIdx]) {
                in >> neuron.bias;
                for (size_t j = 0; j < neuron.weights.size(); j++) {
                    in >> neuron.weights[j];
                }
                if (!in) {
                    return false;
                }
            }
        }

        return true;
    }
};
