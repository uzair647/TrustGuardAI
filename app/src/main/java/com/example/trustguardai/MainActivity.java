package com.example.trustguardai;

import android.content.res.AssetFileDescriptor;
import android.os.Bundle;
import android.widget.Button;
import android.widget.EditText;
import android.widget.TextView;

import androidx.appcompat.app.AppCompatActivity;

import org.tensorflow.lite.Interpreter;

import java.io.BufferedReader;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.HashMap;
import java.util.Map;

public class MainActivity extends AppCompatActivity {

    private EditText inputReview;
    private Button btnPredict;
    private TextView resultText;

    private Interpreter interpreter;

    private final Map<String, Integer> vocab = new HashMap<>();

    private static final int MAX_WORDS = 5000;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        inputReview = findViewById(R.id.inputReview);
        btnPredict = findViewById(R.id.btnPredict);
        resultText = findViewById(R.id.resultText);

        try {
            interpreter = new Interpreter(loadModelFile());
            loadVocabulary();
        } catch (Exception e) {
            resultText.setText(R.string.error_model_failed);
            e.printStackTrace();
        }

        btnPredict.setOnClickListener(v -> predictReview());
    }

    private void predictReview() {

        String review = inputReview.getText().toString().trim();

        if (review.isEmpty()) {
            resultText.setText(R.string.error_empty_review);
            return;
        }

        float[][] input = preprocessText(review);

        float[][] output = new float[1][1];

        interpreter.run(input, output);

        float prediction = output[0][0];

        if (prediction > 0.5f) {
            resultText.setText(R.string.prediction_fake);
        } else {
            resultText.setText(R.string.prediction_genuine);
        }
    }

    private MappedByteBuffer loadModelFile() throws IOException {

        AssetFileDescriptor fileDescriptor =
                getAssets().openFd("fake_review_model.tflite");

        FileInputStream inputStream =
                new FileInputStream(fileDescriptor.getFileDescriptor());

        FileChannel fileChannel = inputStream.getChannel();

        long startOffset = fileDescriptor.getStartOffset();

        long declaredLength = fileDescriptor.getDeclaredLength();

        return fileChannel.map(
                FileChannel.MapMode.READ_ONLY,
                startOffset,
                declaredLength
        );
    }

    private void loadVocabulary() throws IOException {

        InputStream is = getAssets().open("vocab.txt");

        BufferedReader reader =
                new BufferedReader(new InputStreamReader(is));

        String line;

        int index = 0;

        while ((line = reader.readLine()) != null) {

            vocab.put(line.trim(), index);

            index++;
        }

        reader.close();
    }

    private float[][] preprocessText(String text) {

        float[][] vector = new float[1][MAX_WORDS];

        text = text.toLowerCase();

        String[] words = text.split("\\s+");

        for (String word : words) {

            Integer idx = vocab.get(word);

            if (idx != null && idx < MAX_WORDS) {
                vector[0][idx] = 1;
            }
        }

        return vector;
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();

        if (interpreter != null) {
            interpreter.close();
        }
    }
}