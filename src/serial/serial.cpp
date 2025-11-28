// serial.cpp

// Compilar: 
//      clang++ -O3 -std=c++17 serial.cpp -o serial
// Ejecutar: 
//   ./serial libros/*.txt

#include <iostream>
#include <fstream>
#include <map>
#include <vector>
#include <string>
#include <chrono>
#include <sstream>
#include <cctype>
#include <cstdlib>
using namespace std;
using Clock = chrono::high_resolution_clock;

string clean_token(const string &s) {
    string out;
    out.reserve(s.size());
    for (char c : s) {
        if (isalpha(static_cast<unsigned char>(c)) || isdigit(static_cast<unsigned char>(c))) {
            out.push_back(tolower(static_cast<unsigned char>(c)));
        } // else drop punctuation
    }
    return out;
}

map<string,int> process_file_counts(const string &filename, vector<pair<string, map<string,int>>> &doc_counts) {
    ifstream ifs(filename);
    map<string,int> local_vocab;
    if (!ifs.is_open()) {
        cerr << "No se pudo abrir " << filename << "\n";
        return local_vocab;
    }
    
    // LEER TODA LA LÍNEA (formato: palabra1,palabra2,palabra3,...)
    string line;
    if (!getline(ifs, line)) {
        return local_vocab;
    }
    
    map<string,int> counts;
    
    // DIVIDIR POR COMAS usando stringstream
    stringstream ss(line);
    string word;
    
    while (getline(ss, word, ',')) {
        string t = clean_token(word);
        if (t.size() > 0) {
            counts[t]++;
            local_vocab[t] = 1;
        }
    }
    
    doc_counts.push_back({filename, counts});
    return local_vocab;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        cerr << "Uso: " << argv[0] << " archivo1.txt archivo2.txt ...\n";
        return 1;
    }

    auto t0 = Clock::now();

    vector<pair<string, map<string,int>>> doc_counts; // pair<nombre, map<word,count>>
    map<string,int> vocab_global;

    for (int i = 1; i < argc; ++i) {
        map<string,int> local = process_file_counts(argv[i], doc_counts);
        for (auto &p : local) vocab_global[p.first] = 1;
    }

    // Create output dir if not exists
    system("mkdir -p output");

    // Build ordered vocabulary vector from map (std::map sorts keys)
    vector<string> vocab_list;
    for (auto &p : vocab_global) vocab_list.push_back(p.first);

    // Write vocab.txt
    ofstream vocab_ofs("output/vocab.txt");
    for (auto &w : vocab_list) vocab_ofs << w << "\n";
    vocab_ofs.close();

    // Write matriz_serial.csv
    ofstream csv_ofs("output/matriz_serial.csv");
    csv_ofs << "documento";
    for (auto &w : vocab_list) csv_ofs << "," << w;
    csv_ofs << "\n";

    for (auto &doc : doc_counts) {
        csv_ofs << doc.first;
        for (auto &w : vocab_list) {
            int c = 0;
            auto it = doc.second.find(w);
            if (it != doc.second.end()) c = it->second;
            csv_ofs << "," << c;
        }
        csv_ofs << "\n";
    }
    csv_ofs.close();

    auto t1 = Clock::now();
    double seconds = chrono::duration<double>(t1 - t0).count();

    // Append tiempo
    ofstream t_ofs("output/tiempos.txt", ios::app);
    t_ofs << "serial: " << seconds << " segundos\n";
    t_ofs.close();

    cout << "serial terminado. vocab: " << vocab_list.size() << " palabras. documentos: " << doc_counts.size() << "\n";
    cout << "Tiempo serial: " << seconds << " segundos\n";

    return 0;
}