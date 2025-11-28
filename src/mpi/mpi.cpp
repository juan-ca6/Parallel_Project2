// mpi.cpp

// Compilar: 
//      mpic++ -O3 -std=c++17 mpi.cpp -o mpi

// Ejecutar: 
//      mpirun -np 4 ./mpi libros/*.txt

#include <mpi.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <string>
#include <vector>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>

using namespace std;
using Clock = chrono::high_resolution_clock;

string clean_token(const string &s) {
    string out;
    out.reserve(s.size());
    for (char c : s) {
        if (isalpha((unsigned char)c) || isdigit((unsigned char)c)) {
            out.push_back(tolower((unsigned char)c));
        }
    }
    return out;
}

unordered_map<string, int> process_file_counts(const string &filename) {
    ifstream ifs(filename);
    unordered_map<string, int> counts;
    
    if (!ifs.is_open()) {
        cerr << "No se pudo abrir " << filename << "\n";
        return counts;
    }
    
    string line;
    if (!getline(ifs, line)) return counts;
    
    string word;
    stringstream ss(line);

    while (getline(ss, word, ',')) {
        string t = clean_token(word);
        if (!t.empty()) counts[t]++;
    }

    return counts;
}

// Empaquetar vector<string> como 1 gran buffer
string pack_string_list(const vector<string> &v) {
    string out;
    for (auto &s : v) {
        out.append(s);
        out.push_back('\n');
    }
    return out;
}

// Desempaquetar lista de palabras
vector<string> unpack_string_list(const string &buf) {
    vector<string> out;
    string temp;
    stringstream ss(buf);
    while (getline(ss, temp)) {
        if (!temp.empty()) out.push_back(temp);
    }
    return out;
}

// Empaquetar conteos (solo palabra:freq\n)
string pack_counts(const unordered_map<string,int> &m) {
    string out;
    out.reserve(m.size() * 12);
    for (auto &p : m) {
        out.append(p.first);
        out.push_back(':');
        out.append(to_string(p.second));
        out.push_back('\n');
    }
    return out;
}

// Desempaquetar conteos
unordered_map<string,int> unpack_counts(const string &buf) {
    unordered_map<string,int> m;
    string line;
    string key;
    string val;

    stringstream ss(buf);
    while (getline(ss, line)) {
        size_t pos = line.find(':');
        if (pos == string::npos) continue;
        key = line.substr(0, pos);
        val = line.substr(pos + 1);
        m[key] = stoi(val);
    }
    return m;
}

int main(int argc, char* argv[]) {

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == 0) cerr << "Uso: " << argv[0] << " archivo1.txt archivo2.txt ..." << endl;
        MPI_Finalize();
        return 1;
    }

    auto t0 = Clock::now();

    int total_files = argc - 1;
    vector<string> all_files;
    for (int i = 1; i < argc; i++) all_files.push_back(argv[i]);

    int base = total_files / size;
    int rem = total_files % size;

    int start = rank * base + min(rank, rem);
    int end = start + base + (rank < rem ? 1 : 0);

    vector<string> local_filenames;
    vector<unordered_map<string,int>> local_counts;
    unordered_map<string,int> local_vocab;

    for (int i = start; i < end; i++) {
        auto counts = process_file_counts(all_files[i]);

        local_filenames.push_back(all_files[i]);
        local_counts.push_back(counts);

        for (auto &p : counts)
            local_vocab[p.first] = 1;
    }

    // PACK vocab local
    vector<string> vocab_words;
    vocab_words.reserve(local_vocab.size());
    for (auto &p : local_vocab)
        vocab_words.push_back(p.first);

    string vocab_buffer = pack_string_list(vocab_words);
    int vocab_size = vocab_buffer.size();

    // Root recibe todos los vocabularios
    vector<string> global_vocab_vec;

    if (rank == 0) {
        // Primero: añadir propio vocab
        auto local_unpacked = unpack_string_list(vocab_buffer);
        global_vocab_vec.insert(global_vocab_vec.end(),
                                local_unpacked.begin(),
                                local_unpacked.end());

        // Recibir de otros procesos
        for (int p = 1; p < size; p++) {
            int recv_size;
            MPI_Status st;
            MPI_Recv(&recv_size, 1, MPI_INT, p, 10, MPI_COMM_WORLD, &st);

            vector<char> buf(recv_size);
            MPI_Recv(buf.data(), recv_size, MPI_CHAR, p, 11, MPI_COMM_WORLD, &st);

            string s(buf.begin(), buf.end());
            auto unpacked = unpack_string_list(s);

            global_vocab_vec.insert(global_vocab_vec.end(),
                                    unpacked.begin(),
                                    unpacked.end());
        }

    } else {
        MPI_Send(&vocab_size, 1, MPI_INT, 0, 10, MPI_COMM_WORLD);
        MPI_Send(vocab_buffer.data(), vocab_size, MPI_CHAR, 0, 11, MPI_COMM_WORLD);
    }

    // Now send doc counts
    if (rank == 0) {

        vector<pair<string, unordered_map<string,int>>> global_docs;

        // Agregar locales
        for (size_t i = 0; i < local_filenames.size(); i++)
            global_docs.push_back({local_filenames[i], local_counts[i]});

        // Recibir remotos
        for (int p = 1; p < size; p++) {

            MPI_Status st;
            int docs;
            MPI_Recv(&docs, 1, MPI_INT, p, 20, MPI_COMM_WORLD, &st);

            for (int d = 0; d < docs; d++) {
                int fname_len;
                MPI_Recv(&fname_len, 1, MPI_INT, p, 21, MPI_COMM_WORLD, &st);

                vector<char> fname_buf(fname_len);
                MPI_Recv(fname_buf.data(), fname_len, MPI_CHAR, p, 22, MPI_COMM_WORLD, &st);
                string fname(fname_buf.begin(), fname_buf.end());

                int count_buf_size;
                MPI_Recv(&count_buf_size, 1, MPI_INT, p, 23, MPI_COMM_WORLD, &st);

                vector<char> cb(count_buf_size);
                MPI_Recv(cb.data(), count_buf_size, MPI_CHAR, p, 24, MPI_COMM_WORLD, &st);

                string count_str(cb.begin(), cb.end());
                auto m = unpack_counts(count_str);

                global_docs.push_back({fname, m});
            }
        }

        // Convert global vocab to ordered
        sort(global_vocab_vec.begin(), global_vocab_vec.end());
        global_vocab_vec.erase(unique(global_vocab_vec.begin(), global_vocab_vec.end()), global_vocab_vec.end());

        // Output
        system("mkdir -p output");

        ofstream vocab_of("output/vocab.txt");
        for (auto &w : global_vocab_vec) vocab_of << w << "\n";
        vocab_of.close();

        ofstream csv("output/matriz_mpi.csv");
        csv << "documento";
        for (auto &w : global_vocab_vec) csv << "," << w;
        csv << "\n";

        for (auto &doc : global_docs) {
            csv << doc.first;
            for (auto &w : global_vocab_vec) {
                int val = 0;
                auto it = doc.second.find(w);
                if (it != doc.second.end()) val = it->second;
                csv << "," << val;
            }
            csv << "\n";
        }
        csv.close();

        auto t1 = Clock::now();
        double secs = chrono::duration<double>(t1 - t0).count();

        ofstream t("output/tiempos.txt", ios::app);
        t << "mpi (" << size << " procesos): " << secs << " segundos\n";
        t.close();

        cout << "MPI TERMINADO. vocab: " 
            << global_vocab_vec.size() 
            << " palabras. docs: " 
            << global_docs.size() 
            << "\nTiempo: " << secs << " seg\n";
    }

    else {
        // ENVIAR DOC COUNTS
        int docs = local_filenames.size();
        MPI_Send(&docs, 1, MPI_INT, 0, 20, MPI_COMM_WORLD);

        for (size_t i = 0; i < local_filenames.size(); i++) {
            const string &fname = local_filenames[i];
            string counts_str = pack_counts(local_counts[i]);

            int flen = fname.size();
            MPI_Send(&flen, 1, MPI_INT, 0, 21, MPI_COMM_WORLD);
            MPI_Send(fname.data(), flen, MPI_CHAR, 0, 22, MPI_COMM_WORLD);

            int clen = counts_str.size();
            MPI_Send(&clen, 1, MPI_INT, 0, 23, MPI_COMM_WORLD);
            MPI_Send(counts_str.data(), clen, MPI_CHAR, 0, 24, MPI_COMM_WORLD);
        }
    }

    MPI_Finalize();
    return 0;
}