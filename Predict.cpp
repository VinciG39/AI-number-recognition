#include <iostream>
#include <string>
#include <vector>

#include "NeuralNet.cpp"

static int argmax(const std::vector<double>& values) {
    int idx = 0;
    for (size_t i = 1; i < values.size(); i++) {
        if (values[i] > values[idx]) idx = static_cast<int>(i);
    }
    return idx;
}

int main() {
    NeuralNet net({1}); 

    if (!net.loadModel("model/model.txt")) {
        std::cerr << "Error: could not load model.txt (run training first).\n";
        return 1;
    }

    std::vector<double> input;
    input.reserve(64);

    std::string line;
    while (input.size() < 64 && std::getline(std::cin, line)) {
        for (char c : line) {
            if (c == '0' || c == '1') {
                input.push_back(c - '0');
                if (input.size() == 64) break;
            }
        }
    }

    auto outputs = net.forward(input);
    int predicted = argmax(outputs);

    std::cout << "\nPredicted digit: " << predicted << " | Confidence: " << outputs[predicted] << "\n";

    return 0;
}
